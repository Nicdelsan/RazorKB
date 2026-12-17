//! Reranker client for a `/v1/rerank` endpoint (llama-server `--reranking`, Jina/Cohere-style API).
//!
//! A cross-encoder reads the query together with each candidate and scores the pair, which is slower
//! than embedding search (~1 s for 30 candidates) but much better at paraphrased questions.

#[derive(Debug, thiserror::Error)]
pub enum RerankError {
    #[error("rerank request to {url} failed: {message}")]
    Http { url: String, message: String },
    #[error("unexpected rerank response: {0}")]
    BadResponse(String),
}

pub trait Reranker {
    fn model_id(&self) -> &str;
    /// Indices into `docs`, most relevant first. Every document appears exactly once.
    fn rerank(&self, query: &str, docs: &[String]) -> Result<Vec<usize>, RerankError>;
}

pub struct HttpReranker {
    base_url: String,
    model_id: String,
}

impl HttpReranker {
    pub fn new(base_url: &str, model_id: &str) -> Self {
        Self {
            base_url: base_url.trim_end_matches('/').to_string(),
            model_id: model_id.to_string(),
        }
    }

    /// Qwen3-Reranker-0.6B, the default deep-search reranker.
    pub fn qwen3_reranker(base_url: &str) -> Self {
        Self::new(base_url, "qwen3-reranker-0.6b")
    }
}

impl Reranker for HttpReranker {
    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn rerank(&self, query: &str, docs: &[String]) -> Result<Vec<usize>, RerankError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let url = format!("{}/v1/rerank", self.base_url);
        let body = serde_json::json!({"model": self.model_id, "query": query, "documents": docs, "top_n": docs.len()});
        let (status, v) =
            crate::http::post_json(&url, &body).map_err(|message| RerankError::Http {
                url: url.clone(),
                message,
            })?;
        if !(200..300).contains(&status) {
            return Err(RerankError::Http {
                url,
                message: format!("HTTP {status}: {v}"),
            });
        }
        let results = v["results"]
            .as_array()
            .ok_or_else(|| RerankError::BadResponse("missing `results` array".into()))?;
        let mut scored: Vec<(usize, f64)> = Vec::with_capacity(results.len());
        for r in results {
            let index = r["index"]
                .as_u64()
                .ok_or_else(|| RerankError::BadResponse("result without `index`".into()))?
                as usize;
            if index >= docs.len() {
                return Err(RerankError::BadResponse(format!(
                    "result index {index} out of range (0..{})",
                    docs.len()
                )));
            }
            let score = r["relevance_score"].as_f64().ok_or_else(|| {
                RerankError::BadResponse("result without `relevance_score`".into())
            })?;
            scored.push((index, score));
        }
        scored.sort_by(|a, b| b.1.total_cmp(&a.1)); // stable: equal scores keep response order
        let mut seen = vec![false; docs.len()];
        let mut order: Vec<usize> = Vec::with_capacity(docs.len());
        for (i, _) in scored {
            if !seen[i] {
                seen[i] = true;
                order.push(i);
            }
        }
        // documents the server did not return keep their original relative order at the end
        order.extend((0..docs.len()).filter(|i| !seen[*i]));
        Ok(order)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockConfig, MockLlama};

    fn docs(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn orders_documents_by_relevance_and_returns_every_index_once() {
        let mock = MockLlama::start(MockConfig::default());
        let r = HttpReranker::qwen3_reranker(&mock.base_url());
        let order = r
            .rerank(
                "dissolved gas release during cavitation",
                &docs(&[
                    "turbulence closure models",
                    "gas release from the dissolved state during cavitation",
                    "nozzle geometry details",
                ]),
            )
            .unwrap();
        assert_eq!(order[0], 1, "the passage sharing the query words wins");
        let mut sorted = order.clone();
        sorted.sort();
        assert_eq!(sorted, vec![0, 1, 2]);
        assert_eq!(r.model_id(), "qwen3-reranker-0.6b");
    }

    #[test]
    fn no_documents_means_no_request() {
        let mock = MockLlama::start(MockConfig::default());
        let r = HttpReranker::new(&mock.base_url(), "m");
        assert!(r.rerank("anything", &[]).unwrap().is_empty());
        assert_eq!(mock.rerank_requests(), 0);
    }

    #[test]
    fn an_out_of_range_index_in_the_response_is_an_error() {
        let mock = MockLlama::start(MockConfig {
            rerank_bad_index: true,
            ..Default::default()
        });
        let r = HttpReranker::new(&mock.base_url(), "m");
        let err = r
            .rerank("query words", &docs(&["one", "two"]))
            .unwrap_err()
            .to_string();
        assert!(err.contains("index"), "{err}");
    }

    #[test]
    fn an_unreachable_server_names_the_url() {
        let r = HttpReranker::new("http://127.0.0.1:9", "m");
        let err = r.rerank("q", &docs(&["a"])).unwrap_err().to_string();
        assert!(err.contains("127.0.0.1:9"), "{err}");
    }

    #[test]
    fn equal_scores_keep_the_original_order() {
        let mock = MockLlama::start(MockConfig::default());
        let r = HttpReranker::new(&mock.base_url(), "m");
        let order = r
            .rerank("zzzz", &docs(&["first doc", "second doc", "third doc"]))
            .unwrap();
        assert_eq!(order, vec![0, 1, 2]);
    }
}
