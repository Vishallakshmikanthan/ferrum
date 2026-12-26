//! Async HTTP/SSE concurrency sweep benchmark client for `ferrum bench`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use ferrum_core::{FerrumError, Result};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::Semaphore;

/// Configuration for `ferrum bench`.
#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub url: String,
    pub model: String,
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f32,
    pub concurrency_levels: Vec<usize>,
    pub requests_per_level: usize,
    pub stream: bool,
    pub api_key: Option<String>,
    pub timeout_secs: u64,
    pub output: Option<PathBuf>,
}

/// Raw measurement for one benchmark request.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestSample {
    pub status_code: u16,
    pub succeeded: bool,
    pub ttft_ms: f64,
    pub e2e_ms: f64,
    pub tpot_ms: f64,
    pub output_chunks_or_tokens: usize,
    pub error: Option<String>,
}

/// Aggregated statistics for one concurrency level.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcurrencyLevelReport {
    pub concurrency: usize,
    pub total_requests: usize,
    pub succeeded: usize,
    pub failed: usize,
    pub error_rate: f64,
    pub wall_duration_secs: f64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub e2e_p50_ms: f64,
    pub e2e_p95_ms: f64,
    pub e2e_p99_ms: f64,
    pub tpot_p50_ms: f64,
    pub total_output_units: usize,
    pub aggregate_output_units_per_sec: f64,
    pub samples: Vec<RequestSample>,
}

/// Full benchmark sweep JSON report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    pub target_url: String,
    pub model: String,
    pub stream: bool,
    pub max_tokens: usize,
    pub requests_per_level: usize,
    pub levels: Vec<ConcurrencyLevelReport>,
}

/// Parses comma-separated positive concurrency levels (for example, `"1,2,4"`).
pub fn parse_concurrency_list(raw: &str) -> Result<Vec<usize>> {
    let mut levels = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: usize = trimmed.parse().map_err(|err| {
            FerrumError::invalid_input(format!(
                "invalid concurrency value {trimmed:?} in {raw:?}: {err}"
            ))
        })?;
        if val == 0 {
            return Err(FerrumError::invalid_input("concurrency level must be >= 1"));
        }
        levels.push(val);
    }
    if levels.is_empty() {
        return Err(FerrumError::invalid_input(
            "concurrency list must contain at least one positive integer",
        ));
    }
    Ok(levels)
}

/// Executes the benchmark sweep against a live HTTP/SSE `ferrum serve` endpoint.
pub async fn execute_bench(opts: BenchOptions) -> Result<BenchReport> {
    if opts.requests_per_level == 0 {
        return Err(FerrumError::invalid_input(
            "requests_per_level must be >= 1",
        ));
    }
    let endpoint = format!("{}/v1/chat/completions", opts.url.trim_end_matches('/'));
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(opts.timeout_secs.max(1)))
        .build()
        .map_err(|err| FerrumError::Internal {
            message: format!("failed to build bench HTTP client: {err}"),
        })?;

    let mut levels = Vec::with_capacity(opts.concurrency_levels.len());

    for &conc in &opts.concurrency_levels {
        let sem = Arc::new(Semaphore::new(conc));
        let t_level = Instant::now();
        let mut tasks = Vec::with_capacity(opts.requests_per_level);

        for _ in 0..opts.requests_per_level {
            let permit =
                Arc::clone(&sem)
                    .acquire_owned()
                    .await
                    .map_err(|_| FerrumError::Internal {
                        message: "benchmark semaphore closed unexpectedly".to_string(),
                    })?;
            let client_c = client.clone();
            let ep = endpoint.clone();
            let model = opts.model.clone();
            let prompt = opts.prompt.clone();
            let max_tokens = opts.max_tokens;
            let temperature = opts.temperature;
            let stream = opts.stream;
            let api_key = opts.api_key.clone();

            tasks.push(tokio::spawn(async move {
                let sample = run_one_request(
                    client_c,
                    ep,
                    model,
                    prompt,
                    max_tokens,
                    temperature,
                    stream,
                    api_key,
                )
                .await;
                drop(permit);
                sample
            }));
        }

        let mut samples = Vec::with_capacity(tasks.len());
        for t in tasks {
            let s = t.await.map_err(|err| FerrumError::Internal {
                message: format!("benchmark worker task panicked: {err}"),
            })?;
            samples.push(s);
        }
        let wall_secs = t_level.elapsed().as_secs_f64();
        levels.push(summarize_level(conc, wall_secs, samples));
    }

    let report = BenchReport {
        target_url: opts.url,
        model: opts.model,
        stream: opts.stream,
        max_tokens: opts.max_tokens,
        requests_per_level: opts.requests_per_level,
        levels,
    };

    if let Some(ref out_path) = opts.output {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|err| FerrumError::io_with_path(parent.display().to_string(), err))?;
        }
        let mut rendered =
            serde_json::to_string_pretty(&report).map_err(|err| FerrumError::Internal {
                message: format!("failed serializing benchmark report: {err}"),
            })?;
        rendered.push('\n');
        fs::write(out_path, rendered)
            .map_err(|err| FerrumError::io_with_path(out_path.display().to_string(), err))?;
    }

    Ok(report)
}

/// Formats a compact human-readable benchmark table.
pub fn format_bench_report(report: &BenchReport) -> String {
    let mut out = String::new();
    out.push_str("=== FERRUM HTTP/SSE Benchmark Summary ===\n");
    out.push_str(&format!(
        "Target: {} | Model: {} | Stream: {} | max_tokens: {}\n\n",
        report.target_url, report.model, report.stream, report.max_tokens
    ));
    out.push_str(
        "Conc | OK/Total | Err%  | TTFT p50 | TTFT p95 | TPOT p50 | E2E p50  | E2E p95  | Out/s\n",
    );
    out.push_str(
        "-----+----------+-------+----------+----------+----------+----------+----------+--------\n",
    );
    for lvl in &report.levels {
        out.push_str(&format!(
            "{:>4} | {:>3}/{:<4} | {:>5.1} | {:>6.1}ms | {:>6.1}ms | {:>6.2}ms | {:>6.1}ms | {:>6.1}ms | {:>6.1}\n",
            lvl.concurrency,
            lvl.succeeded,
            lvl.total_requests,
            lvl.error_rate * 100.0,
            lvl.ttft_p50_ms,
            lvl.ttft_p95_ms,
            lvl.tpot_p50_ms,
            lvl.e2e_p50_ms,
            lvl.e2e_p95_ms,
            lvl.aggregate_output_units_per_sec,
        ));
    }
    out
}

#[allow(clippy::too_many_arguments)]
async fn run_one_request(
    client: reqwest::Client,
    endpoint: String,
    model: String,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    stream: bool,
    api_key: Option<String>,
) -> RequestSample {
    let payload = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    });

    let mut req = client.post(&endpoint).json(&payload);
    if let Some(ref key) = api_key {
        req = req.bearer_auth(key);
    }

    let t0 = Instant::now();
    let resp = match req.send().await {
        Ok(r) => r,
        Err(err) => {
            return RequestSample {
                status_code: 0,
                succeeded: false,
                ttft_ms: 0.0,
                e2e_ms: t0.elapsed().as_secs_f64() * 1_000.0,
                tpot_ms: 0.0,
                output_chunks_or_tokens: 0,
                error: Some(err.to_string()),
            };
        }
    };

    let status = resp.status().as_u16();
    if !resp.status().is_success() {
        let err_body = resp.text().await.unwrap_or_default();
        return RequestSample {
            status_code: status,
            succeeded: false,
            ttft_ms: 0.0,
            e2e_ms: t0.elapsed().as_secs_f64() * 1_000.0,
            tpot_ms: 0.0,
            output_chunks_or_tokens: 0,
            error: Some(format!("HTTP {status}: {err_body}")),
        };
    }

    if !stream {
        match resp.json::<serde_json::Value>().await {
            Ok(body) => {
                let e2e = t0.elapsed().as_secs_f64() * 1_000.0;
                let comp = body["usage"]["completion_tokens"].as_u64().unwrap_or(0) as usize;
                let tpot = if comp > 1 { e2e / (comp as f64) } else { 0.0 };
                RequestSample {
                    status_code: status,
                    succeeded: true,
                    ttft_ms: e2e,
                    e2e_ms: e2e,
                    tpot_ms: tpot,
                    output_chunks_or_tokens: comp,
                    error: None,
                }
            }
            Err(err) => RequestSample {
                status_code: status,
                succeeded: false,
                ttft_ms: 0.0,
                e2e_ms: t0.elapsed().as_secs_f64() * 1_000.0,
                tpot_ms: 0.0,
                output_chunks_or_tokens: 0,
                error: Some(err.to_string()),
            },
        }
    } else {
        let mut bytes_stream = resp.bytes_stream();
        let mut buf = String::new();
        let mut first_token_ms: Option<f64> = None;
        let mut content_chunks = 0usize;
        let mut saw_done = false;

        while let Some(chunk_res) = bytes_stream.next().await {
            match chunk_res {
                Ok(bytes) => {
                    buf.push_str(&String::from_utf8_lossy(&bytes));
                    while let Some(nl) = buf.find('\n') {
                        let line = buf[..nl].trim().to_string();
                        buf.drain(..=nl);
                        if let Some(data) = line.strip_prefix("data:") {
                            let payload_str = data.trim();
                            if payload_str == "[DONE]" {
                                saw_done = true;
                            } else if let Ok(v) =
                                serde_json::from_str::<serde_json::Value>(payload_str)
                                && let Some(content) = v["choices"][0]["delta"]["content"].as_str()
                                && !content.is_empty()
                            {
                                if first_token_ms.is_none() {
                                    first_token_ms = Some(t0.elapsed().as_secs_f64() * 1_000.0);
                                }
                                content_chunks += 1;
                            }
                        }
                    }
                }
                Err(err) => {
                    return RequestSample {
                        status_code: status,
                        succeeded: false,
                        ttft_ms: first_token_ms.unwrap_or(0.0),
                        e2e_ms: t0.elapsed().as_secs_f64() * 1_000.0,
                        tpot_ms: 0.0,
                        output_chunks_or_tokens: content_chunks,
                        error: Some(err.to_string()),
                    };
                }
            }
        }

        let e2e = t0.elapsed().as_secs_f64() * 1_000.0;
        let ttft = first_token_ms.unwrap_or(e2e);
        let tpot = if content_chunks > 1 {
            (e2e - ttft).max(0.0) / ((content_chunks - 1) as f64)
        } else {
            0.0
        };
        RequestSample {
            status_code: status,
            succeeded: saw_done,
            ttft_ms: ttft,
            e2e_ms: e2e,
            tpot_ms: tpot,
            output_chunks_or_tokens: content_chunks,
            error: if saw_done {
                None
            } else {
                Some("SSE stream terminated without [DONE]".to_string())
            },
        }
    }
}

fn summarize_level(
    concurrency: usize,
    wall_secs: f64,
    samples: Vec<RequestSample>,
) -> ConcurrencyLevelReport {
    let total = samples.len();
    let ok_samples: Vec<&RequestSample> = samples.iter().filter(|s| s.succeeded).collect();
    let succeeded = ok_samples.len();
    let failed = total - succeeded;
    let error_rate = if total > 0 {
        (failed as f64) / (total as f64)
    } else {
        0.0
    };

    let ttfts: Vec<f64> = ok_samples.iter().map(|s| s.ttft_ms).collect();
    let e2es: Vec<f64> = ok_samples.iter().map(|s| s.e2e_ms).collect();
    let tpots: Vec<f64> = ok_samples
        .iter()
        .filter(|s| s.tpot_ms > 0.0)
        .map(|s| s.tpot_ms)
        .collect();
    let total_units: usize = ok_samples.iter().map(|s| s.output_chunks_or_tokens).sum();
    let throughput = if wall_secs > 0.0 {
        (total_units as f64) / wall_secs
    } else {
        0.0
    };

    ConcurrencyLevelReport {
        concurrency,
        total_requests: total,
        succeeded,
        failed,
        error_rate,
        wall_duration_secs: wall_secs,
        ttft_p50_ms: percentile(&ttfts, 0.50),
        ttft_p95_ms: percentile(&ttfts, 0.95),
        e2e_p50_ms: percentile(&e2es, 0.50),
        e2e_p95_ms: percentile(&e2es, 0.95),
        e2e_p99_ms: percentile(&e2es, 0.99),
        tpot_p50_ms: percentile(&tpots, 0.50),
        total_output_units: total_units,
        aggregate_output_units_per_sec: throughput,
        samples,
    }
}

fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let idx = (((sorted.len() - 1) as f64) * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_concurrency_lists_and_computes_percentiles() {
        assert_eq!(
            parse_concurrency_list("1,2,4,8").expect("ok"),
            vec![1, 2, 4, 8]
        );
        assert!(parse_concurrency_list("0").is_err());
        assert!(parse_concurrency_list("").is_err());
        assert_eq!(percentile(&[10.0, 20.0, 30.0, 40.0, 50.0], 0.50), 30.0);
        assert_eq!(percentile(&[], 0.95), 0.0);
    }
}
