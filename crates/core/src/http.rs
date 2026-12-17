//! Tiny blocking JSON-over-HTTP helper shared by the embedding and reranking clients.
//! Plain HTTP only (the model servers run on localhost); non-2xx statuses are returned, not raised,
//! so callers can react to e.g. HTTP 400 "input too large".

use std::sync::OnceLock;
use std::time::Duration;

fn agent() -> &'static ureq::Agent {
    static AGENT: OnceLock<ureq::Agent> = OnceLock::new();
    AGENT.get_or_init(|| {
        let config = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(600)))
            .build();
        ureq::Agent::new_with_config(config)
    })
}

/// POST `body` as JSON; returns (status, parsed JSON body or the raw text as a JSON string).
pub(crate) fn post_json(
    url: &str,
    body: &serde_json::Value,
) -> Result<(u16, serde_json::Value), String> {
    let mut resp = agent()
        .post(url)
        .send_json(body)
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| e.to_string())?;
    let value = serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
    Ok((status, value))
}
