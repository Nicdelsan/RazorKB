//! Folder scan + content-hash cache planning.
//!
//! `scan_folder` walks a corpus folder and hashes every supported file.
//! `plan` compares that result against a previously stored `Manifest` and
//! says what must be (re)processed, what can be skipped, and what to delete.
//! Persistence of the manifest lives in the store layer, not here.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum ScanError {
    #[error("not a directory: {0}")]
    NotADirectory(PathBuf),
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SourceKind {
    Pdf,
    Markdown,
    Text,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScannedFile {
    /// Path relative to the scanned root (stable across machines/moves of the root).
    pub rel_path: PathBuf,
    pub kind: SourceKind,
    /// BLAKE3 hex digest of the file contents.
    pub hash: String,
    pub size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheEntry {
    pub hash: String,
    /// Version of the parse/chunk/embed pipeline that produced the stored data.
    pub pipeline_version: u32,
}

pub type Manifest = BTreeMap<PathBuf, CacheEntry>;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ScanPlan {
    pub new: Vec<ScannedFile>,
    pub changed: Vec<ScannedFile>,
    pub unchanged: Vec<PathBuf>,
    pub removed: Vec<PathBuf>,
}

impl ScanPlan {
    /// Files that need (re)processing, new first.
    pub fn to_process(&self) -> impl Iterator<Item = &ScannedFile> {
        self.new.iter().chain(self.changed.iter())
    }
}

/// Map a file extension (case-insensitive) to a supported source kind.
pub fn kind_of(path: &Path) -> Option<SourceKind> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    match ext.as_str() {
        "pdf" => Some(SourceKind::Pdf),
        "md" | "markdown" => Some(SourceKind::Markdown),
        "txt" => Some(SourceKind::Text),
        _ => None,
    }
}

fn is_hidden(entry: &walkdir::DirEntry) -> bool {
    // The root itself may legitimately be a dot-directory (e.g. a temp dir).
    entry.depth() > 0 && entry.file_name().to_string_lossy().starts_with('.')
}

fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut reader = std::fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    hasher.update_reader(&mut reader)?;
    Ok(hasher.finalize().to_hex().to_string())
}

/// Walk `root`, hash every supported file, return results sorted by `rel_path`.
/// Hidden files/directories (name starts with `.`) are skipped.
///
/// Symlinks are not followed (walkdir default), so they are skipped.
pub fn scan_folder(root: &Path) -> Result<Vec<ScannedFile>, ScanError> {
    if !root.is_dir() {
        return Err(ScanError::NotADirectory(root.to_path_buf()));
    }
    let io_err = |path: &Path, source: std::io::Error| ScanError::Io {
        path: path.to_path_buf(),
        source,
    };

    let mut out = Vec::new();
    let walker = walkdir::WalkDir::new(root)
        .into_iter()
        .filter_entry(|e| !is_hidden(e));
    for entry in walker {
        let entry = entry.map_err(|e| {
            let path = e.path().unwrap_or(root).to_path_buf();
            let source = e
                .into_io_error()
                .unwrap_or_else(|| std::io::Error::other("walk error"));
            ScanError::Io { path, source }
        })?;
        if !entry.file_type().is_file() {
            continue;
        }
        let Some(kind) = kind_of(entry.path()) else {
            continue;
        };
        let size = entry
            .metadata()
            .map_err(|e| io_err(entry.path(), e.into()))?
            .len();
        let hash = hash_file(entry.path()).map_err(|e| io_err(entry.path(), e))?;
        let rel_path = entry
            .path()
            .strip_prefix(root)
            .expect("walkdir yields paths under root")
            .to_path_buf();
        out.push(ScannedFile {
            rel_path,
            kind,
            hash,
            size,
        });
    }
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

/// Compare a fresh scan with the stored manifest.
/// A file is `unchanged` only if both its hash and the pipeline version match.
pub fn plan(scanned: &[ScannedFile], manifest: &Manifest, pipeline_version: u32) -> ScanPlan {
    let mut plan = ScanPlan::default();
    let mut seen = std::collections::BTreeSet::new();
    for f in scanned {
        seen.insert(&f.rel_path);
        match manifest.get(&f.rel_path) {
            None => plan.new.push(f.clone()),
            Some(c) if c.hash == f.hash && c.pipeline_version == pipeline_version => {
                plan.unchanged.push(f.rel_path.clone())
            }
            Some(_) => plan.changed.push(f.clone()),
        }
    }
    plan.removed = manifest
        .keys()
        .filter(|p| !seen.contains(p))
        .cloned()
        .collect();
    plan
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    fn write(root: &Path, rel: &str, bytes: &[u8]) {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, bytes).unwrap();
    }

    fn file(rel: &str, hash: &str) -> ScannedFile {
        ScannedFile {
            rel_path: PathBuf::from(rel),
            kind: SourceKind::Pdf,
            hash: hash.into(),
            size: 1,
        }
    }

    fn entry(hash: &str, v: u32) -> CacheEntry {
        CacheEntry {
            hash: hash.into(),
            pipeline_version: v,
        }
    }

    // ---- kind_of ----

    #[test]
    fn kind_of_maps_supported_extensions_case_insensitively() {
        assert_eq!(kind_of(Path::new("a.pdf")), Some(SourceKind::Pdf));
        assert_eq!(kind_of(Path::new("A.PDF")), Some(SourceKind::Pdf));
        assert_eq!(kind_of(Path::new("n.md")), Some(SourceKind::Markdown));
        assert_eq!(kind_of(Path::new("n.markdown")), Some(SourceKind::Markdown));
        assert_eq!(kind_of(Path::new("n.txt")), Some(SourceKind::Text));
    }

    #[test]
    fn kind_of_rejects_unsupported_or_missing_extension() {
        assert_eq!(kind_of(Path::new("a.docx")), None);
        assert_eq!(kind_of(Path::new("a.png")), None);
        assert_eq!(kind_of(Path::new("README")), None);
    }

    // ---- scan_folder ----

    #[test]
    fn scan_finds_supported_files_recursively_sorted_with_relative_paths() {
        let d = tempdir().unwrap();
        write(d.path(), "b.pdf", b"pdf-b");
        write(d.path(), "sub/a.md", b"# note");
        write(d.path(), "sub/deep/c.txt", b"text");
        let got = scan_folder(d.path()).unwrap();
        let paths: Vec<_> = got.iter().map(|f| f.rel_path.clone()).collect();
        assert_eq!(
            paths,
            vec![
                PathBuf::from("b.pdf"),
                PathBuf::from("sub/a.md"),
                PathBuf::from("sub/deep/c.txt"),
            ]
        );
        assert_eq!(got[0].kind, SourceKind::Pdf);
        assert_eq!(got[1].kind, SourceKind::Markdown);
        assert_eq!(got[2].kind, SourceKind::Text);
        assert_eq!(got[0].size, 5);
    }

    #[test]
    fn scan_ignores_unsupported_and_hidden_files_and_dirs() {
        let d = tempdir().unwrap();
        write(d.path(), "keep.pdf", b"x");
        write(d.path(), "image.png", b"x");
        write(d.path(), ".hidden.pdf", b"x");
        write(d.path(), ".git/inside.md", b"x");
        write(d.path(), ".razorkb/store.md", b"x");
        let got = scan_folder(d.path()).unwrap();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].rel_path, PathBuf::from("keep.pdf"));
    }

    #[test]
    fn scan_hash_depends_on_content_only() {
        let d = tempdir().unwrap();
        write(d.path(), "a.pdf", b"same");
        write(d.path(), "b.pdf", b"same");
        write(d.path(), "c.pdf", b"different");
        let got = scan_folder(d.path()).unwrap();
        assert_eq!(got[0].hash, got[1].hash);
        assert_ne!(got[0].hash, got[2].hash);
        assert_eq!(got[0].hash, blake3::hash(b"same").to_hex().to_string());
    }

    #[test]
    fn scan_empty_folder_is_empty() {
        let d = tempdir().unwrap();
        assert!(scan_folder(d.path()).unwrap().is_empty());
    }

    #[test]
    fn scan_missing_or_non_directory_root_errors() {
        let d = tempdir().unwrap();
        assert!(matches!(
            scan_folder(&d.path().join("nope")),
            Err(ScanError::NotADirectory(_))
        ));
        write(d.path(), "f.pdf", b"x");
        assert!(matches!(
            scan_folder(&d.path().join("f.pdf")),
            Err(ScanError::NotADirectory(_))
        ));
    }

    // ---- plan ----

    #[test]
    fn plan_all_new_when_manifest_empty() {
        let scanned = vec![file("a.pdf", "h1"), file("b.pdf", "h2")];
        let p = plan(&scanned, &Manifest::new(), 1);
        assert_eq!(p.new.len(), 2);
        assert!(p.changed.is_empty() && p.unchanged.is_empty() && p.removed.is_empty());
    }

    #[test]
    fn plan_second_run_is_noop() {
        let scanned = vec![file("a.pdf", "h1")];
        let mut m = Manifest::new();
        m.insert("a.pdf".into(), entry("h1", 1));
        let p = plan(&scanned, &m, 1);
        assert_eq!(p.unchanged, vec![PathBuf::from("a.pdf")]);
        assert_eq!(p.to_process().count(), 0);
        assert!(p.removed.is_empty());
    }

    #[test]
    fn plan_detects_changed_content() {
        let scanned = vec![file("a.pdf", "h2")];
        let mut m = Manifest::new();
        m.insert("a.pdf".into(), entry("h1", 1));
        let p = plan(&scanned, &m, 1);
        assert_eq!(p.changed.len(), 1);
        assert!(p.new.is_empty() && p.unchanged.is_empty());
    }

    #[test]
    fn plan_pipeline_version_bump_reprocesses_unchanged_content() {
        let scanned = vec![file("a.pdf", "h1")];
        let mut m = Manifest::new();
        m.insert("a.pdf".into(), entry("h1", 1));
        let p = plan(&scanned, &m, 2);
        assert_eq!(p.changed.len(), 1);
        assert!(p.unchanged.is_empty());
    }

    #[test]
    fn plan_detects_removed_files() {
        let scanned = vec![file("a.pdf", "h1")];
        let mut m = Manifest::new();
        m.insert("a.pdf".into(), entry("h1", 1));
        m.insert("gone.pdf".into(), entry("h9", 1));
        let p = plan(&scanned, &m, 1);
        assert_eq!(p.removed, vec![PathBuf::from("gone.pdf")]);
    }

    #[test]
    fn plan_renamed_file_is_new_plus_removed() {
        let scanned = vec![file("new_name.pdf", "h1")];
        let mut m = Manifest::new();
        m.insert("old_name.pdf".into(), entry("h1", 1));
        let p = plan(&scanned, &m, 1);
        assert_eq!(p.new.len(), 1);
        assert_eq!(p.removed, vec![PathBuf::from("old_name.pdf")]);
    }

    #[test]
    fn plan_mixed_scenario() {
        let scanned = vec![
            file("keep.pdf", "k"),
            file("edit.pdf", "e2"),
            file("add.pdf", "a"),
        ];
        let mut m = Manifest::new();
        m.insert("keep.pdf".into(), entry("k", 3));
        m.insert("edit.pdf".into(), entry("e1", 3));
        m.insert("del.pdf".into(), entry("d", 3));
        let p = plan(&scanned, &m, 3);
        assert_eq!(p.unchanged, vec![PathBuf::from("keep.pdf")]);
        assert_eq!(p.changed[0].rel_path, PathBuf::from("edit.pdf"));
        assert_eq!(p.new[0].rel_path, PathBuf::from("add.pdf"));
        assert_eq!(p.removed, vec![PathBuf::from("del.pdf")]);
    }
}
