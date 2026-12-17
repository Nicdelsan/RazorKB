//! Figures: group image/chart blocks with the caption below them, and find "Fig. N" references in prose.
//!
//! Layout parsers emit a multi-panel figure as several image/chart blocks followed by one caption block
//! ("Fig. 2. Mesh study: (a) pressure ..."); panel labels ("(a)") and split table captions arrive as
//! separate caption blocks. The paragraphs that cite a figure ("Fig. 3a shows ...") are the authors' own
//! interpretation of it, so linking them to the figure is the cheapest route to its meaning.

use crate::chunk::{Block, BlockKind};

/// A reference to a figure in prose: number ("3", "A1") and optional panel letter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FigureRef {
    pub number: String,
    pub panel: Option<String>,
}

fn alpha(c: Option<&char>) -> bool {
    c.is_some_and(|c| c.is_alphabetic())
}

fn ci_at(c: &[char], i: usize, pat: &str) -> bool {
    pat.chars()
        .enumerate()
        .all(|(k, p)| c.get(i + k).is_some_and(|x| x.eq_ignore_ascii_case(&p)))
}

fn skip_ws(c: &[char], mut i: usize) -> usize {
    while c.get(i).is_some_and(|x| x.is_whitespace()) {
        i += 1;
    }
    i
}

/// A figure number at `i`: digits ("3", "3.1"), or an appendix letter plus digits ("A1", "B.2" -> "B2").
fn parse_number(c: &[char], i: usize) -> Option<(String, usize)> {
    let mut k = i;
    let mut num = String::new();
    if c.get(k).is_some_and(|x| x.is_ascii_uppercase()) {
        num.push(c[k]);
        k += 1;
        if c.get(k) == Some(&'.') {
            k += 1;
        }
    }
    let digits_start = k;
    while c.get(k).is_some_and(|x| x.is_ascii_digit()) {
        num.push(c[k]);
        k += 1;
    }
    if k == digits_start {
        return None;
    }
    if c.get(k) == Some(&'.') && c.get(k + 1).is_some_and(|x| x.is_ascii_digit()) {
        num.push('.');
        k += 1;
        while c.get(k).is_some_and(|x| x.is_ascii_digit()) {
            num.push(c[k]);
            k += 1;
        }
    }
    Some((num, k))
}

/// After a number: an optional panel (`.a`, `a`, `(a)`) with an optional range (`e-f`).
fn parse_panels(c: &[char], mut p: usize) -> (Vec<char>, usize) {
    let lower = |x: Option<&char>| x.is_some_and(|x| x.is_ascii_lowercase());
    let mut first = None;
    if c.get(p) == Some(&'.') && lower(c.get(p + 1)) && !alpha(c.get(p + 2)) {
        first = Some(c[p + 1]);
        p += 2;
    } else if lower(c.get(p)) && !alpha(c.get(p + 1)) {
        first = Some(c[p]);
        p += 1;
    } else if c.get(p) == Some(&'(') && lower(c.get(p + 1)) && c.get(p + 2) == Some(&')') {
        first = Some(c[p + 1]);
        p += 3;
    }
    let Some(f) = first else {
        return (Vec::new(), p);
    };
    let mut panels = vec![f];
    if matches!(c.get(p), Some('-') | Some('\u{2013}'))
        && lower(c.get(p + 1))
        && !alpha(c.get(p + 2))
    {
        let last = c[p + 1];
        if last > f {
            panels = (f..=last).collect();
        } else {
            panels.push(last);
        }
        p += 2;
    }
    (panels, p)
}

fn parse_figure_group(c: &[char], start: usize) -> (Vec<FigureRef>, usize) {
    let mut k = start;
    if ci_at(c, k, "ure") {
        k += 3;
    }
    let mut plural = false;
    if ci_at(c, k, "s") && !alpha(c.get(k + 1)) {
        plural = true;
        k += 1;
    }
    if alpha(c.get(k)) {
        return (Vec::new(), start); // "figment", "figures" handled above; anything else is not a reference
    }
    if c.get(k) == Some(&'.') {
        k += 1;
    }
    k = skip_ws(c, k);
    let Some((number, mut p)) = parse_number(c, k) else {
        return (Vec::new(), start);
    };
    let (panels, np) = parse_panels(c, p);
    p = np;
    let mut out: Vec<FigureRef> = if panels.is_empty() {
        vec![FigureRef {
            number: number.clone(),
            panel: None,
        }]
    } else {
        panels
            .iter()
            .map(|x| FigureRef {
                number: number.clone(),
                panel: Some(x.to_string()),
            })
            .collect()
    };
    if plural {
        loop {
            let q = skip_ws(c, p);
            if matches!(c.get(q), Some('-') | Some('\u{2013}')) {
                if let (Some((end, np)), Ok(first)) =
                    (parse_number(c, q + 1), number.parse::<u32>())
                {
                    if let Ok(last) = end.parse::<u32>()
                        && last > first
                        && last - first <= 20
                    {
                        out.extend((first + 1..=last).map(|n| FigureRef {
                            number: n.to_string(),
                            panel: None,
                        }));
                    }
                    p = np;
                }
                break;
            }
            let after_sep = if matches!(c.get(q), Some(',') | Some('&')) {
                q + 1
            } else if ci_at(c, q, "and") && c.get(q + 3).is_some_and(|x| x.is_whitespace()) {
                q + 3
            } else {
                break;
            };
            match parse_number(c, skip_ws(c, after_sep)) {
                Some((n, np)) => {
                    out.push(FigureRef {
                        number: n,
                        panel: None,
                    });
                    p = np;
                }
                None => break,
            }
        }
    }
    (out, p)
}

/// All figure references in `text`, in order of appearance, without duplicates.
/// Understands `Fig. 3`, `Fig. 3.a`, `Fig. 3a`, `Fig. 3(b)`, `Figure 2`, `Figs. 3 and 4`, `Figs. 3-5`,
/// `Fig. 5.e-f`; case-insensitive; "config. 3" does not match.
pub fn figure_references(text: &str) -> Vec<FigureRef> {
    let c: Vec<char> = text.chars().collect();
    let mut out: Vec<FigureRef> = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let at_word_start = i == 0 || !c[i - 1].is_alphanumeric();
        if at_word_start && ci_at(&c, i, "fig") {
            let (refs, next) = parse_figure_group(&c, i + 3);
            for r in refs {
                if !out.contains(&r) {
                    out.push(r);
                }
            }
            i = next.max(i + 3);
        } else {
            i += 1;
        }
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FigureKind {
    /// Only image blocks (schematics, photographs, contours).
    Image,
    /// Only chart blocks (data plots).
    Chart,
    Mixed,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Figure {
    /// "2", "A1"; `None` for a figure whose caption was not recognised.
    pub number: Option<String>,
    /// "Fig. 2" (empty when there is no number).
    pub label: String,
    /// Caption text after the label ("" when uncaptioned).
    pub caption: String,
    /// The caption block's text exactly as parsed, including the "Fig. 2." label ("" when uncaptioned).
    pub raw_caption: String,
    pub page: u32,
    /// Union of the panel boxes (page coordinates of the parser); `None` if no image block was found.
    pub bbox: Option<[f32; 4]>,
    pub panels: Vec<[f32; 4]>,
    pub kind: FigureKind,
    /// Indices of the image/chart blocks in the input slice.
    pub blocks: Vec<usize>,
    /// Index of the caption block in the input slice.
    pub caption_block: Option<usize>,
}

/// "Fig. 2. text", "Figure 4: text", "FIG. 5 text" -> (number, body). Panel labels, "FIG." alone and
/// table captions are not figure captions.
fn parse_caption(content: &str) -> Option<(String, String)> {
    let c: Vec<char> = content.trim().chars().collect();
    if !ci_at(&c, 0, "fig") {
        return None;
    }
    let mut k = 3;
    if ci_at(&c, k, "ure") {
        k += 3;
    }
    if alpha(c.get(k)) {
        return None;
    }
    if c.get(k) == Some(&'.') {
        k += 1;
    }
    k = skip_ws(&c, k);
    let (number, mut p) = parse_number(&c, k)?;
    if matches!(c.get(p), Some('.') | Some(':')) {
        p += 1;
    }
    let body: String = c[p..].iter().collect::<String>().trim().to_string();
    Some((number, body))
}

fn union(boxes: &[[f32; 4]]) -> Option<[f32; 4]> {
    boxes.iter().copied().reduce(|a, b| {
        [
            a[0].min(b[0]),
            a[1].min(b[1]),
            a[2].max(b[2]),
            a[3].max(b[3]),
        ]
    })
}

fn build(
    blocks: &[Block],
    members: &[usize],
    caption: Option<(usize, String, String, u32)>,
) -> Figure {
    let panels: Vec<[f32; 4]> = members.iter().filter_map(|&i| blocks[i].bbox).collect();
    let charts = members
        .iter()
        .filter(|&&i| blocks[i].kind == BlockKind::Chart)
        .count();
    let kind = if charts == 0 {
        FigureKind::Image
    } else if charts == members.len() {
        FigureKind::Chart
    } else {
        FigureKind::Mixed
    };
    let page = caption
        .as_ref()
        .map(|c| c.3)
        .or_else(|| members.first().map(|&i| blocks[i].page))
        .unwrap_or(0);
    let (number, label, text, caption_block) = match caption {
        Some((idx, number, text, _)) => (
            Some(number.clone()),
            format!("Fig. {number}"),
            text,
            Some(idx),
        ),
        None => (None, String::new(), String::new(), None),
    };
    Figure {
        number,
        label,
        caption: text,
        raw_caption: caption_block
            .map(|i| blocks[i].content.trim().to_string())
            .unwrap_or_default(),
        page,
        bbox: union(&panels),
        panels,
        kind,
        blocks: members.to_vec(),
        caption_block,
    }
}

/// Group image/chart blocks (in reading order) with the caption that follows them.
pub fn extract_figures(blocks: &[Block]) -> Vec<Figure> {
    let mut out = Vec::new();
    let mut pending: Vec<usize> = Vec::new();

    // uncaptioned images, grouped by consecutive page
    fn flush(blocks: &[Block], pending: &mut Vec<usize>, out: &mut Vec<Figure>) {
        let mut group: Vec<usize> = Vec::new();
        for &i in pending.iter() {
            if group
                .last()
                .is_some_and(|&g| blocks[g].page != blocks[i].page)
            {
                out.push(build(blocks, &group, None));
                group.clear();
            }
            group.push(i);
        }
        if !group.is_empty() {
            out.push(build(blocks, &group, None));
        }
        pending.clear();
    }

    for (i, b) in blocks.iter().enumerate() {
        match b.kind {
            BlockKind::Figure | BlockKind::Chart => pending.push(i),
            BlockKind::Caption => {
                if let Some((number, body)) = parse_caption(&b.content) {
                    let (same, other): (Vec<usize>, Vec<usize>) =
                        pending.drain(..).partition(|&k| blocks[k].page == b.page);
                    let mut other = other;
                    flush(blocks, &mut other, &mut out);
                    out.push(build(blocks, &same, Some((i, number, body, b.page))));
                }
            }
            _ => {}
        }
    }
    flush(blocks, &mut pending, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(kind: BlockKind, page: u32, content: &str, bbox: [f32; 4]) -> Block {
        Block {
            kind,
            page,
            content: content.into(),
            latex: None,
            bbox: Some(bbox),
        }
    }
    fn image(page: u32, bbox: [f32; 4]) -> Block {
        b(BlockKind::Figure, page, "", bbox)
    }
    fn chart(page: u32, bbox: [f32; 4]) -> Block {
        b(BlockKind::Chart, page, "", bbox)
    }
    fn caption(page: u32, text: &str) -> Block {
        b(BlockKind::Caption, page, text, [0.0, 900.0, 500.0, 950.0])
    }
    fn text(page: u32, s: &str) -> Block {
        b(BlockKind::Text, page, s, [0.0, 0.0, 1.0, 1.0])
    }
    fn refs(s: &str) -> Vec<(String, Option<String>)> {
        figure_references(s)
            .into_iter()
            .map(|r| (r.number, r.panel))
            .collect()
    }
    fn r(n: &str, p: Option<&str>) -> (String, Option<String>) {
        (n.to_string(), p.map(String::from))
    }

    // ---- figure_references ----

    #[test]
    fn plain_references_in_their_common_forms() {
        assert_eq!(refs("as shown in Fig. 3 above"), vec![r("3", None)]);
        assert_eq!(refs("see Figure 12"), vec![r("12", None)]);
        assert_eq!(refs("(FIG. 4)"), vec![r("4", None)]);
        assert_eq!(refs("In fig 2 we"), vec![r("2", None)]);
    }

    #[test]
    fn panel_letters_in_every_spelling() {
        assert_eq!(refs("Fig. 3.a reports"), vec![r("3", Some("a"))]);
        assert_eq!(refs("Fig. 3a reports"), vec![r("3", Some("a"))]);
        assert_eq!(refs("Fig. 3(b) shows"), vec![r("3", Some("b"))]);
        assert_eq!(
            refs("Fig. 5.e-f"),
            vec![r("5", Some("e")), r("5", Some("f"))]
        );
        assert_eq!(
            refs("Fig. 5.c-e"),
            vec![r("5", Some("c")), r("5", Some("d")), r("5", Some("e"))]
        );
    }

    #[test]
    fn a_sentence_ending_period_is_not_a_panel() {
        assert_eq!(
            refs("results are in Fig. 2. A new sentence starts"),
            vec![r("2", None)]
        );
        assert_eq!(refs("Fig. 2."), vec![r("2", None)]);
    }

    #[test]
    fn plural_forms_expand_lists_and_ranges() {
        assert_eq!(refs("Figs. 3 and 4"), vec![r("3", None), r("4", None)]);
        assert_eq!(
            refs("Figs. 3, 4 and 6"),
            vec![r("3", None), r("4", None), r("6", None)]
        );
        assert_eq!(
            refs("Figs. 3-5"),
            vec![r("3", None), r("4", None), r("5", None)]
        );
        assert_eq!(
            refs("Figs. 3\u{2013}5"),
            vec![r("3", None), r("4", None), r("5", None)]
        );
        assert_eq!(refs("Figures 7 & 8"), vec![r("7", None), r("8", None)]);
    }

    #[test]
    fn appendix_numbers_are_kept_whole() {
        assert_eq!(
            refs("Fig. A1 and Fig. B.2"),
            vec![r("A1", None), r("B2", None)]
        );
    }

    #[test]
    fn several_references_dedupe_in_order_of_first_appearance() {
        assert_eq!(
            refs("Fig. 2 ... Fig. 1 ... Fig. 2 again"),
            vec![r("2", None), r("1", None)]
        );
        assert_eq!(
            refs("Fig. 2a and Fig. 2b and Fig. 2a"),
            vec![r("2", Some("a")), r("2", Some("b"))]
        );
    }

    #[test]
    fn non_references_are_ignored() {
        assert!(refs("a figure of merit").is_empty());
        assert!(refs("see config. 3 for options").is_empty());
        assert!(refs("the fig tree 3 times").is_empty());
        assert!(refs("Fig. without a number").is_empty());
        assert!(refs("").is_empty());
    }

    // ---- extract_figures ----

    #[test]
    fn one_image_and_its_caption() {
        let blocks = [
            text(1, "intro"),
            image(1, [10.0, 20.0, 110.0, 80.0]),
            caption(1, "Fig. 2. Mesh study: (a) pressure."),
        ];
        let f = extract_figures(&blocks);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].number.as_deref(), Some("2"));
        assert_eq!(f[0].label, "Fig. 2");
        assert_eq!(f[0].caption, "Mesh study: (a) pressure.");
        assert_eq!((f[0].page, f[0].kind), (1, FigureKind::Image));
        assert_eq!(f[0].bbox, Some([10.0, 20.0, 110.0, 80.0]));
        assert_eq!(
            (f[0].blocks.clone(), f[0].caption_block),
            (vec![1], Some(2))
        );
    }

    #[test]
    fn multi_panel_figures_union_their_boxes_and_report_a_chart_kind() {
        let blocks = [
            chart(3, [100.0, 50.0, 300.0, 200.0]),
            chart(3, [320.0, 60.0, 520.0, 210.0]),
            caption(
                3,
                "Fig. 4. Pressure along the wall (left) and centerline (right).",
            ),
        ];
        let f = extract_figures(&blocks);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].panels.len(), 2);
        assert_eq!(f[0].bbox, Some([100.0, 50.0, 520.0, 210.0]));
        assert_eq!(f[0].kind, FigureKind::Chart);
    }

    #[test]
    fn images_and_charts_together_are_mixed() {
        let blocks = [
            image(1, [0.0, 0.0, 10.0, 10.0]),
            chart(1, [20.0, 0.0, 30.0, 10.0]),
            caption(1, "Fig. 1. Setup and results."),
        ];
        assert_eq!(extract_figures(&blocks)[0].kind, FigureKind::Mixed);
    }

    #[test]
    fn panel_labels_and_split_table_captions_do_not_end_a_figure() {
        let blocks = [
            image(3, [0.0, 0.0, 100.0, 100.0]),
            caption(3, "(a)"),
            image(3, [120.0, 0.0, 220.0, 100.0]),
            caption(3, "(b)"),
            caption(3, "FIG."),
            caption(3, "Table 3"),
            caption(3, "Fig. 1. Schematic of the two cases."),
        ];
        let f = extract_figures(&blocks);
        assert_eq!(f.len(), 1, "{f:?}");
        assert_eq!(f[0].panels.len(), 2);
        assert_eq!(f[0].caption, "Schematic of the two cases.");
    }

    #[test]
    fn caption_spellings() {
        for (cap, num, label, body) in [
            ("Fig. 3: text here", "3", "Fig. 3", "text here"),
            ("Figure 4. Text here", "4", "Fig. 4", "Text here"),
            ("FIG. 5 text here", "5", "Fig. 5", "text here"),
            ("Fig. A1. Appendix plot", "A1", "Fig. A1", "Appendix plot"),
            ("Fig. 12.  Spaced  out", "12", "Fig. 12", "Spaced  out"),
        ] {
            let f = extract_figures(&[image(1, [0.0, 0.0, 1.0, 1.0]), caption(1, cap)]);
            assert_eq!(f.len(), 1, "{cap}");
            assert_eq!(
                (
                    f[0].number.as_deref(),
                    f[0].label.as_str(),
                    f[0].caption.as_str()
                ),
                (Some(num), label, body),
                "{cap}"
            );
        }
    }

    #[test]
    fn a_caption_without_an_image_still_makes_a_figure() {
        let f = extract_figures(&[
            text(2, "body"),
            caption(2, "Fig. 7. The OCR missed the picture."),
        ]);
        assert_eq!(f.len(), 1);
        assert_eq!(
            (f[0].bbox, f[0].panels.len(), f[0].blocks.len()),
            (None, 0, 0)
        );
        assert_eq!(f[0].caption, "The OCR missed the picture.");
    }

    #[test]
    fn an_uncaptioned_image_is_kept_without_a_number() {
        let f = extract_figures(&[image(5, [0.0, 0.0, 50.0, 50.0]), text(5, "following text")]);
        assert_eq!(f.len(), 1);
        assert_eq!(
            (
                f[0].number.clone(),
                f[0].label.as_str(),
                f[0].caption.as_str()
            ),
            (None, "", "")
        );
        assert_eq!(f[0].caption_block, None);
    }

    #[test]
    fn images_from_an_earlier_page_are_not_attached_to_a_later_pages_caption() {
        let blocks = [
            image(2, [0.0, 0.0, 10.0, 10.0]),
            caption(3, "Fig. 9. On the next page."),
        ];
        let f = extract_figures(&blocks);
        assert_eq!(f.len(), 2);
        assert_eq!(f[0].number, None, "the page-2 image is uncaptioned");
        assert_eq!(f[1].number.as_deref(), Some("9"));
        assert!(f[1].bbox.is_none());
    }

    #[test]
    fn figures_come_out_in_reading_order() {
        let blocks = [
            image(1, [0.0, 0.0, 1.0, 1.0]),
            caption(1, "Fig. 1. First."),
            text(1, "between"),
            chart(2, [0.0, 0.0, 1.0, 1.0]),
            caption(2, "Fig. 2. Second."),
        ];
        let nums: Vec<_> = extract_figures(&blocks)
            .iter()
            .map(|f| f.number.clone().unwrap())
            .collect();
        assert_eq!(nums, vec!["1", "2"]);
    }

    #[test]
    fn no_figures_and_non_figure_captions_give_nothing() {
        assert!(extract_figures(&[]).is_empty());
        assert!(
            extract_figures(&[
                caption(1, "Table 2"),
                caption(1, "Properties of the fluids.")
            ])
            .is_empty()
        );
    }
}
