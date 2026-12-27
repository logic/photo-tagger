//! Tags pictures with RAM++, for photo galleries such as tenrankai (README.md).

mod api;
mod model;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::Value;

/// tenrankai sends the original when it has no smaller copy yet, and base64
/// adds a third.
const MAX_REQUEST_BYTES: usize = 96 * 1024 * 1024;

struct App {
    tagger: Mutex<model::Tagger>,
    ignore: Vec<String>,
    max_tags: usize,
}

type Failure = (StatusCode, String);

/// Whether the request carries the key. Takes as long for a key that is
/// nearly right as for any other of the same length.
fn has_key(headers: &HeaderMap, key: &str) -> bool {
    let Some(given) = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.as_bytes().strip_prefix(b"Bearer "))
    else {
        return false;
    };
    given.len() == key.len()
        && given
            .iter()
            .zip(key.as_bytes())
            .fold(0, |different, (a, b)| different | (a ^ b))
            == 0
}

/// Turns a request without the key away before its picture is read.
async fn check_key(
    State(key): State<Arc<str>>,
    request: Request,
    next: Next,
) -> Result<Response, StatusCode> {
    if has_key(request.headers(), &key) {
        Ok(next.run(request).await)
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

async fn respond(
    State(app): State<Arc<App>>,
    Json(request): Json<api::Request>,
) -> Result<Json<Value>, Failure> {
    let bad = |e: anyhow::Error| (StatusCode::BAD_REQUEST, format!("{e:#}"));
    let failed = |e: String| (StatusCode::INTERNAL_SERVER_ERROR, e);

    let work = tokio::task::spawn_blocking(move || {
        // One picture at a time, decoding too, to keep the memory in bounds.
        let mut tagger = app.tagger.lock().map_err(|e| failed(e.to_string()))?;
        let picture = request.picture().map_err(bad)?;
        let pixels = model::prepare(&picture).map_err(bad)?;
        tagger
            .tag(pixels, &app.ignore, app.max_tags)
            .map_err(|e| failed(format!("{e:#}")))
    });
    let tags = work.await.map_err(|e| failed(e.to_string()))?;
    match tags {
        Ok(tags) => {
            println!("{} tags", tags.len());
            Ok(Json(api::response(&tags)))
        }
        Err((status, message)) => {
            eprintln!("{status}: {message}");
            Err((status, message))
        }
    }
}

fn setting(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn number(name: &str, default: &str) -> Result<usize> {
    let value = setting(name, default);
    value
        .parse()
        .with_context(|| format!("{name}={value} is not a number"))
}

async fn stop() {
    use tokio::signal::unix::{SignalKind, signal};
    if let Ok(mut term) = signal(SignalKind::terminate()) {
        term.recv().await;
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("--check") {
        // Loads ONNX Runtime, to see that it's there. No model needed.
        println!("{}", ort::info());
        return Ok(());
    }
    let key = setting("API_KEY", "");
    ensure!(!key.is_empty(), "API_KEY is not set");
    let dir = PathBuf::from(setting("MODEL_DIR", "/model"));
    let tagger = model::Tagger::load(&dir, number("THREADS", "2")?)?;
    let app = App {
        tagger: Mutex::new(tagger),
        ignore: setting("IGNORE_TAGS", "")
            .split(',')
            .map(|tag| tag.trim().to_owned())
            .collect(),
        max_tags: number("MAX_TAGS", "15")?,
    };
    let router = Router::new()
        .route("/v1/responses", post(respond))
        .route_layer(middleware::from_fn_with_state(
            Arc::<str>::from(key),
            check_key,
        ))
        .route("/healthz", get(|| async { "ok" }))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .with_state(Arc::new(app));
    let address = setting("LISTEN", "0.0.0.0:8080");
    let listener = tokio::net::TcpListener::bind(&address)
        .await
        .with_context(|| format!("listening on {address}"))?;
    println!("listening on {address}");
    axum::serve(listener, router)
        .with_graceful_shutdown(stop())
        .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asks_with(value: &'static str) -> bool {
        let mut headers = HeaderMap::new();
        headers.insert(header::AUTHORIZATION, value.parse().unwrap());
        has_key(&headers, "secret")
    }

    #[test]
    fn takes_only_the_right_key() {
        assert!(asks_with("Bearer secret"));
        assert!(!asks_with("Bearer secreT"));
        assert!(!asks_with("Bearer secret2"));
        assert!(!asks_with("Bearer "));
        assert!(!asks_with("secret"));
        assert!(!has_key(&HeaderMap::new(), "secret"));
    }
}
