//! Embedding client for an OpenAI-compatible `/v1/embeddings` endpoint (llama-server, Ollama, vLLM...).
//!
//! Query and document prefixes are part of the model's contract (EmbeddingGemma, nomic and Qwen3 all need
//! them), so they are configured with the model id. A model with a small context window answers HTTP 400
//! for a long chunk; such an input is retried with 25% less text until it fits, and counted in `truncated()`.

use std::sync::atomic::AtomicUsize;

#[derive(Debug, thiserror::Error)]
pub enum EmbedError {
    #[error("embedding request to {url} failed: {message}")]
    Http { url: String, message: String },
    #[error("unexpected embedding response: {0}")]
    BadResponse(String),
}

/// Turns text into unit-length vectors. All vectors of one model share a dimension.
pub trait Embedder {
    /// Identifier stored next to every vector this embedder produces.
    fn model_id(&self) -> &str;
    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbedError>;
    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError>;
}

pub struct HttpEmbedder {
    base_url: String,
    model_id: String,
    query_prefix: String,
    doc_prefix: String,
    batch: usize,
    truncated: AtomicUsize,
}

impl HttpEmbedder {
    pub fn new(base_url: &str, model_id: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model_id: model_id.to_string(),
            query_prefix: String::new(),
            doc_prefix: String::new(),
            batch: 8,
            truncated: AtomicUsize::new(0),
        }
    }

    pub fn with_prompts(mut self, query_prefix: &str, doc_prefix: &str) -> Self {
        self.query_prefix = query_prefix.to_string();
        self.doc_prefix = doc_prefix.to_string();
        self
    }

    /// Replace only the query prefix, keeping the document prefix.
    pub fn with_query_prefix(mut self, prefix: &str) -> Self {
        self.query_prefix = prefix.to_string();
        self
    }

    /// Replace only the document prefix, keeping the query prefix.
    pub fn with_doc_prefix(mut self, prefix: &str) -> Self {
        self.doc_prefix = prefix.to_string();
        self
    }

    pub fn with_batch(mut self, batch: usize) -> Self {
        self.batch = batch.max(1);
        self
    }

    /// EmbeddingGemma-2 with its documented retrieval prompts.
    pub fn embedding_gemma2(base_url: &str) -> Self {
        Self::preset(base_url, "embeddinggemma-2")
    }

    /// A known model by name, with its documented prompts. Unknown names get no prefixes
    /// (set them with `with_prompts`). Known: embeddinggemma-2, nomic-v1.5, qwen3-embedding-*.
    pub fn preset(base_url: &str, name: &str) -> Self {
        let (query, doc) = match name {
            "embeddinggemma-2" => ("task: search result | query: ", "title: none | text: "),
            "nomic-v1.5" => ("search_query: ", "search_document: "),
            n if n.starts_with("qwen3-embedding") => (
                "Instruct: Given a question about scientific papers, retrieve the passage that answers it\nQuery: ",
                "",
            ),
            _ => ("", ""),
        };
        Self::new(base_url, name).with_prompts(query, doc)
    }

    /// How many documents had to be shortened to fit the model's context window.
    pub fn truncated(&self) -> usize {
        self.truncated.load(std::sync::atomic::Ordering::SeqCst)
    }
}

enum PostFail {
    TooLarge,
    Other(EmbedError),
}

impl HttpEmbedder {
    fn url(&self) -> String {
        format!("{}/v1/embeddings", self.base_url)
    }

    fn post_inputs(&self, inputs: &[String]) -> Result<Vec<Vec<f32>>, PostFail> {
        let url = self.url();
        let body = serde_json::json!({"model": self.model_id, "input": inputs});
        let (status, v) = crate::http::post_json(&url, &body).map_err(|message| {
            PostFail::Other(EmbedError::Http {
                url: url.clone(),
                message,
            })
        })?;
        if status == 400 {
            return Err(PostFail::TooLarge);
        }
        if !(200..300).contains(&status) {
            return Err(PostFail::Other(EmbedError::Http {
                url,
                message: format!("HTTP {status}: {v}"),
            }));
        }
        let bad = |m: &str| PostFail::Other(EmbedError::BadResponse(m.to_string()));
        let data = v["data"]
            .as_array()
            .ok_or_else(|| bad("missing `data` array"))?;
        let mut rows: Vec<(u64, Vec<f32>)> = Vec::with_capacity(data.len());
        for item in data {
            let index = item["index"]
                .as_u64()
                .ok_or_else(|| bad("item without `index`"))?;
            let emb = item["embedding"]
                .as_array()
                .ok_or_else(|| bad("item without `embedding`"))?;
            let mut vec: Vec<f32> = emb
                .iter()
                .filter_map(|x| x.as_f64().map(|f| f as f32))
                .collect();
            if vec.len() != emb.len() || vec.is_empty() {
                return Err(bad("embedding is empty or not numeric"));
            }
            crate::vector::normalize(&mut vec);
            rows.push((index, vec));
        }
        rows.sort_by_key(|r| r.0);
        if rows.len() != inputs.len() {
            return Err(bad(&format!(
                "expected {} embeddings, got {}",
                inputs.len(),
                rows.len()
            )));
        }
        Ok(rows.into_iter().map(|r| r.1).collect())
    }

    /// One input, shortened by 25% per attempt until the server accepts it.
    fn embed_shrinking(&self, input: &str) -> Result<Vec<f32>, EmbedError> {
        let mut cut = input.to_string();
        loop {
            match self.post_inputs(std::slice::from_ref(&cut)) {
                Ok(mut v) => {
                    if cut.len() != input.len() {
                        self.truncated
                            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                    return Ok(v.remove(0));
                }
                Err(PostFail::TooLarge) => {
                    let keep = cut.chars().count() * 3 / 4;
                    if keep < 50 {
                        return Err(EmbedError::Http {
                            url: self.url(),
                            message: "input is too large for the model even after truncation"
                                .into(),
                        });
                    }
                    cut = cut.chars().take(keep).collect();
                }
                Err(PostFail::Other(e)) => return Err(e),
            }
        }
    }
}

impl Embedder for HttpEmbedder {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn embed_documents(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, EmbedError> {
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(self.batch) {
            let inputs: Vec<String> = batch
                .iter()
                .map(|t| format!("{}{t}", self.doc_prefix))
                .collect();
            match self.post_inputs(&inputs) {
                Ok(v) => out.extend(v),
                Err(PostFail::TooLarge) => {
                    for input in &inputs {
                        out.push(self.embed_shrinking(input)?);
                    }
                }
                Err(PostFail::Other(e)) => return Err(e),
            }
        }
        Ok(out)
    }

    fn embed_query(&self, query: &str) -> Result<Vec<f32>, EmbedError> {
        let input = format!("{}{query}", self.query_prefix);
        match self.post_inputs(std::slice::from_ref(&input)) {
            Ok(mut v) => Ok(v.remove(0)),
            Err(PostFail::TooLarge) => Err(EmbedError::Http {
                url: self.url(),
                message: "query is too large for the model".into(),
            }),
            Err(PostFail::Other(e)) => Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockConfig, MockLlama, hash_embedding};

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }
    fn s(x: &str) -> String {
        x.to_string()
    }

    #[test]
    fn documents_come_back_in_order_unit_length_with_the_server_dimension() {
        let mock = MockLlama::start(MockConfig {
            dim: 32,
            ..Default::default()
        });
        let e = HttpEmbedder::new(&mock.base_url(), "m");
        let out = e
            .embed_documents(&[s("cavitation inception"), s("dissolved gas release")])
            .unwrap();
        assert_eq!(out.len(), 2);
        for v in &out {
            assert_eq!(v.len(), 32);
            assert!((cosine(v, v) - 1.0).abs() < 1e-5, "unit length");
        }
        let expected = hash_embedding("cavitation inception", 32);
        let max_diff = out[0]
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "order preserved (max diff {max_diff})");
        assert_eq!(e.model_id(), "m");
    }

    #[test]
    fn prefixes_are_applied_to_queries_and_documents_separately() {
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::embedding_gemma2(&mock.base_url());
        assert_eq!(e.model_id(), "embeddinggemma-2");
        e.embed_documents(&[s("some passage")]).unwrap();
        e.embed_query("a question").unwrap();
        assert_eq!(
            mock.received_inputs(),
            vec![
                "title: none | text: some passage",
                "task: search result | query: a question"
            ]
        );
    }

    #[test]
    fn similar_texts_are_closer_than_unrelated_ones() {
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::new(&mock.base_url(), "m");
        let docs = e
            .embed_documents(&[
                s("bubble growth in superheated liquid"),
                s("gearbox lubrication oil viscosity"),
            ])
            .unwrap();
        let q = e
            .embed_query("how do bubbles grow in superheated liquid")
            .unwrap();
        assert!(cosine(&q, &docs[0]) > cosine(&q, &docs[1]) + 0.2);
    }

    #[test]
    fn documents_are_sent_in_batches() {
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::new(&mock.base_url(), "m").with_batch(8);
        let texts: Vec<String> = (0..20)
            .map(|i| format!("passage number {i} about flow"))
            .collect();
        let out = e.embed_documents(&texts).unwrap();
        assert_eq!(out.len(), 20);
        assert_eq!(
            mock.embed_requests(),
            3,
            "20 documents at batch 8 = 3 requests"
        );
        assert!(e.embed_documents(&[]).unwrap().is_empty());
        assert_eq!(mock.embed_requests(), 3, "no request for nothing");
    }

    #[test]
    fn an_input_too_large_for_the_model_is_shortened_until_it_fits() {
        let mock = MockLlama::start(MockConfig {
            max_input_chars: Some(100),
            ..Default::default()
        });
        let e = HttpEmbedder::new(&mock.base_url(), "m");
        let long = "alpha ".repeat(60); // 360 chars
        let out = e
            .embed_documents(&[s("short one"), long.clone(), s("another short")])
            .unwrap();
        assert_eq!(out.len(), 3, "every document gets a vector, in order");
        assert_eq!(e.truncated(), 1, "only the long one was shortened");
        let longest_accepted = mock
            .received_inputs()
            .iter()
            .filter(|i| i.chars().count() <= 100)
            .map(|i| i.len())
            .max()
            .unwrap();
        assert!(
            longest_accepted > 50,
            "truncation stops as soon as it fits, not earlier"
        );
    }

    #[test]
    fn an_input_that_never_fits_is_an_error() {
        let mock = MockLlama::start(MockConfig {
            max_input_chars: Some(10),
            ..Default::default()
        });
        let e = HttpEmbedder::new(&mock.base_url(), "m").with_prompts("", &"p".repeat(200));
        assert!(e.embed_documents(&[s("x")]).is_err());
    }

    #[test]
    fn an_unreachable_server_names_the_url() {
        let e = HttpEmbedder::new("http://127.0.0.1:9", "m");
        let err = e.embed_query("hello").unwrap_err().to_string();
        assert!(err.contains("127.0.0.1:9"), "{err}");
    }

    #[test]
    fn presets_apply_each_models_documented_prompts() {
        let mock = MockLlama::start(MockConfig::default());
        let cases = [
            (
                "embeddinggemma-2",
                "title: none | text: d",
                "task: search result | query: q",
            ),
            ("nomic-v1.5", "search_document: d", "search_query: q"),
            (
                "qwen3-embedding-8b",
                "d",
                "Instruct: Given a question about scientific papers, retrieve the passage that answers it\nQuery: q",
            ),
            ("some-unknown-model", "d", "q"),
        ];
        for (name, doc, query) in cases {
            let e = HttpEmbedder::preset(&mock.base_url(), name);
            assert_eq!(e.model_id(), name);
            let before = mock.received_inputs().len();
            e.embed_documents(&[s("d")]).unwrap();
            e.embed_query("q").unwrap();
            assert_eq!(
                mock.received_inputs()[before..],
                [doc.to_string(), query.to_string()],
                "preset {name}"
            );
        }
    }

    #[test]
    fn prefixes_can_be_overridden_one_at_a_time() {
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::preset(&mock.base_url(), "nomic-v1.5").with_query_prefix("Q: ");
        e.embed_documents(&[s("d")]).unwrap();
        e.embed_query("q").unwrap();
        assert_eq!(
            mock.received_inputs(),
            vec!["search_document: d", "Q: q"],
            "doc prefix kept from the preset"
        );
        let e2 = HttpEmbedder::preset(&mock.base_url(), "nomic-v1.5").with_doc_prefix("");
        e2.embed_documents(&[s("d")]).unwrap();
        e2.embed_query("q").unwrap();
        assert_eq!(mock.received_inputs()[2..], ["d", "search_query: q"]);
    }

    #[test]
    fn a_trailing_slash_in_the_base_url_is_fine() {
        let mock = MockLlama::start(MockConfig::default());
        let e = HttpEmbedder::new(&format!("{}/", mock.base_url()), "m");
        assert!(e.embed_query("works").is_ok());
    }
}
