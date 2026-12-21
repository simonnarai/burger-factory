//! Bearer and `x-api-key` authentication middleware compatible with oMLX and Anthropic SDKs.

use std::path::{Path, PathBuf};

use axum::extract::{Request, State};
use axum::http::{header, Method};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};

use crate::error::ApiError;

/// API key authentication configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AuthConfig {
    pub api_key: Option<String>,
}

impl AuthConfig {
    /// Disable API key authentication.
    pub fn none() -> Self {
        Self { api_key: None }
    }

    /// Construct from an optional key string, normalizing empty/whitespace keys to `None`.
    pub fn new(api_key: Option<String>) -> Self {
        let normalized = api_key
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        Self {
            api_key: normalized,
        }
    }

    /// Read an API key from `path` (trimmed). Returns `AuthConfig::none()` if missing or empty.
    pub fn from_file(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(contents) => Self::new(Some(contents)),
            Err(_) => Self::none(),
        }
    }

    /// Read an API key from `BF_API_KEY` or `OMLX_API_KEY` environment variables.
    pub fn from_env() -> Self {
        let from_var = std::env::var("BF_API_KEY")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .or_else(|| {
                std::env::var("OMLX_API_KEY")
                    .ok()
                    .filter(|v| !v.trim().is_empty())
            });
        Self::new(from_var)
    }

    /// Check `BF_API_KEY` / `OMLX_API_KEY` env override first, then fall back to `path`.
    pub fn from_env_or_file(path: &Path) -> Self {
        let env_cfg = Self::from_env();
        if env_cfg.api_key.is_some() {
            return env_cfg;
        }
        Self::from_file(path)
    }

    /// Load authentication config matching oMLX defaults:
    /// checks `BF_API_KEY` / `OMLX_API_KEY` env overrides, then `~/.omlx/api_key.txt`.
    pub fn from_omlx_default() -> Self {
        let env_cfg = Self::from_env();
        if env_cfg.api_key.is_some() {
            return env_cfg;
        }
        match default_omlx_key_path() {
            Some(path) => Self::from_file(&path),
            None => Self::none(),
        }
    }
}

fn default_omlx_key_path() -> Option<PathBuf> {
    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".omlx").join("api_key.txt"))
}

/// Constant-time byte-slice equality comparison.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let x = if i < a.len() { a[i] } else { 0 };
        let y = if i < b.len() { b[i] } else { 0 };
        diff |= usize::from(x ^ y);
    }
    diff == 0
}

fn extract_bearer_token(header_val: &str) -> Option<&str> {
    let (scheme, token) = header_val.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    if token.is_empty() {
        None
    } else {
        Some(token)
    }
}

/// Axum middleware enforcing optional Bearer or `x-api-key` authentication.
///
/// - `GET /health` and CORS `OPTIONS` requests always bypass authentication.
/// - When `AuthConfig::api_key` is `Some(expected)`, accepts either
///   `Authorization: Bearer <key>` or `x-api-key: <key>` using constant-time comparison.
pub async fn auth_middleware(
    State(auth): State<AuthConfig>,
    req: Request,
    next: Next,
) -> Response {
    if req.method() == Method::OPTIONS {
        return next.run(req).await;
    }
    if req.method() == Method::GET && req.uri().path() == "/health" {
        return next.run(req).await;
    }

    let Some(expected) = auth.api_key.as_deref() else {
        return next.run(req).await;
    };
    let expected_bytes = expected.as_bytes();

    let bearer_ok = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(extract_bearer_token)
        .is_some_and(|tok| constant_time_eq(tok.as_bytes(), expected_bytes));

    let x_api_key_ok = req
        .headers()
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .is_some_and(|tok| constant_time_eq(tok.trim().as_bytes(), expected_bytes));

    if bearer_ok || x_api_key_ok {
        return next.run(req).await;
    }

    let is_anthropic = req.uri().path().starts_with("/v1/messages");
    let err = ApiError::unauthorized("Invalid or missing API key");
    if is_anthropic {
        err.into_anthropic().into_response()
    } else {
        err.into_response()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constant_time_eq_checks_content_and_length() {
        assert!(constant_time_eq(b"secret-123", b"secret-123"));
        assert!(!constant_time_eq(b"secret-123", b"secret-124"));
        assert!(!constant_time_eq(b"secret-123", b"secret-12"));
        assert!(!constant_time_eq(b"", b"a"));
        assert!(constant_time_eq(b"", b""));
    }

    #[test]
    fn auth_config_from_file_trims_and_handles_missing() {
        let dir = std::env::temp_dir().join(format!("bf_auth_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let key_path = dir.join("api_key.txt");
        std::fs::write(&key_path, "  sk-omlx-test-key \n").unwrap();

        let cfg = AuthConfig::from_file(&key_path);
        assert_eq!(cfg.api_key.as_deref(), Some("sk-omlx-test-key"));

        let empty_path = dir.join("empty.txt");
        std::fs::write(&empty_path, "   \n").unwrap();
        assert_eq!(AuthConfig::from_file(&empty_path).api_key, None);

        let missing_path = dir.join("does_not_exist.txt");
        assert_eq!(AuthConfig::from_file(&missing_path).api_key, None);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
