//! An OpenAI-compatible endpoint for other apps. It forwards to the loaded
//! worker, which keeps its own private port and key.
use super::*;
use axum::{
    Router,
    body::{Body, Bytes},
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, HeaderValue, Method, StatusCode, Uri, header},
    response::{IntoResponse, Response},
};
use sha2::{Digest, Sha256};
use std::net::{IpAddr, Ipv4Addr, UdpSocket};
use tokio::sync::watch;

const ROUTES: [&str; 5] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
    "/v1/messages/count_tokens",
];
const WAIT: Duration = Duration::from_secs(15 * 60);

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Options {
    pub on: bool,
    pub port: u16,
    /// Listen on every interface. Always requires the key.
    pub network: bool,
    pub require_key: bool,
    pub key: String,
    /// Let pages on other origins call the server.
    pub web: bool,
    /// Load a library model when a request needs one.
    pub autoload: bool,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            on: false,
            port: 8642,
            network: false,
            require_key: false,
            key: String::new(),
            web: false,
            autoload: true,
        }
    }
}
impl Options {
    fn guarded(&self) -> bool {
        self.require_key || self.network
    }
}

#[derive(Clone, Serialize)]
struct Entry {
    id: u64,
    at: u64,
    route: String,
    status: u16,
    ms: u64,
    tokens: Option<u64>,
    tps: Option<f64>,
    done: bool,
}
#[derive(Default)]
pub struct Server {
    stop: Option<watch::Sender<bool>>,
    starting: bool,
    error: Option<String>,
    serial: u64,
    log: VecDeque<Entry>,
}
impl Server {
    /// Requests still being answered.
    pub fn active(&self) -> usize {
        self.log.iter().filter(|e| !e.done).count()
    }
}

/// The name other apps use for a model.
pub fn model_name(m: &Model) -> String {
    crate::model::slug(if m.unified { "Qwen4 35B A3B" } else { &m.name })
}
// Connecting a UDP socket picks the outgoing address without sending anything.
fn lan_address() -> Option<IpAddr> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).ok()?;
    socket.connect((Ipv4Addr::new(192, 0, 2, 1), 9)).ok()?;
    Some(socket.local_addr().ok()?.ip()).filter(|ip| !ip.is_loopback() && !ip.is_unspecified())
}
pub fn new_key() -> Result<String> {
    let mut random = [0u8; 24];
    getrandom::fill(&mut random).map_err(|_| anyhow::anyhow!("No secure random source"))?;
    let hex = random
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    Ok(format!("sk-mosaic-{hex}"))
}

impl Studio {
    pub(super) fn api_view(&self) -> Value {
        let o = &self.book.server;
        let models = self.book.models.iter().map(|m| {
            json!({"name": model_name(m), "loaded": self.engine.as_ref()
                .is_some_and(|e| !e.stopped() && e.config.as_ref().is_some_and(|c| c.model == *m))})
        });
        json!({
            "on": o.on, "running": self.api.stop.is_some(), "starting": self.api.starting,
            "error": self.api.error, "port": o.port, "network": o.network,
            "require_key": o.guarded(), "key": o.key, "web": o.web, "autoload": o.autoload,
            "address": o.network.then(lan_address).flatten(),
            "models": models.collect::<Vec<_>>(), "routes": ROUTES,
            "active": self.api.active(), "log": self.api.log.iter().rev().collect::<Vec<_>>(),
        })
    }
    pub(super) fn api_idle(&self) -> Result<()> {
        ensure!(
            self.api.active() == 0,
            "Another app is using the model through the local server. Try again when it finishes, or stop the server."
        );
        Ok(())
    }
    /// Apply the saved options. Existing connections end when they change.
    pub(super) fn restart_api(&mut self, core: &App) {
        if let Some(stop) = self.api.stop.take() {
            let _ = stop.send(true);
        }
        self.api.error = None;
        self.api.starting = self.book.server.on;
        if !self.book.server.on {
            return;
        }
        if self.book.server.key.is_empty() {
            match new_key() {
                Ok(key) => self.book.server.key = key,
                Err(e) => {
                    self.api.starting = false;
                    self.api.error = Some(e.to_string());
                    return;
                }
            }
        }
        let (stop, closed) = watch::channel(false);
        self.api.stop = Some(stop);
        let options = self.book.server.clone();
        let core = core.clone();
        core.rt.clone().spawn(async move {
            let host = if options.network {
                Ipv4Addr::UNSPECIFIED
            } else {
                Ipv4Addr::LOCALHOST
            };
            // A restart can briefly race the previous listener.
            let mut listener = tokio::net::TcpListener::bind((host, options.port)).await;
            for _ in 0..10 {
                if listener.is_ok() || *closed.borrow() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
                listener = tokio::net::TcpListener::bind((host, options.port)).await;
            }
            if *closed.borrow() {
                return;
            }
            let listener = core.update(|s, _| {
                s.api.starting = false;
                listener
                    .map_err(|e| {
                        s.api.stop = None;
                        s.api.error = Some(if e.kind() == std::io::ErrorKind::AddrInUse {
                            format!(
                                "Port {} is already in use. Choose another one.",
                                options.port
                            )
                        } else {
                            format!("Could not open port {}. {e}", options.port)
                        });
                    })
                    .ok()
            });
            let Some(listener) = listener else { return };
            let gate = Gate {
                core,
                options: Arc::new(options),
                closed: closed.clone(),
            };
            let app = Router::new()
                .fallback(handle)
                .layer(DefaultBodyLimit::max(32 * 1024 * 1024))
                .with_state(gate);
            let _ = axum::serve(listener, app)
                .with_graceful_shutdown(finished(closed))
                .await;
        });
    }
}
async fn finished(mut closed: watch::Receiver<bool>) {
    let _ = closed.wait_for(|stop| *stop).await;
}

#[derive(Clone)]
struct Gate {
    core: App,
    options: Arc<Options>,
    closed: watch::Receiver<bool>,
}
struct Problem(StatusCode, String);
impl IntoResponse for Problem {
    fn into_response(self) -> Response {
        let kind = match self.0 {
            StatusCode::UNAUTHORIZED => "authentication_error",
            s if s.is_client_error() => "invalid_request_error",
            _ => "server_error",
        };
        let body = json!({"error": {"message": self.1, "type": kind, "code": self.0.as_u16()}});
        (self.0, axum::Json(body)).into_response()
    }
}
fn refuse<T>(status: StatusCode, text: impl Into<String>) -> std::result::Result<T, Problem> {
    Err(Problem(status, text.into()))
}

fn local_host(authority: &str) -> bool {
    let host = authority
        .rsplit_once(':')
        .filter(|(_, port)| port.bytes().all(|b| b.is_ascii_digit()))
        .map_or(authority, |(host, _)| host);
    host.eq_ignore_ascii_case("localhost") || matches!(host, "127.0.0.1" | "[::1]")
}
/// Web pages need permission. Local pages and desktop apps do not.
fn local_origin(origin: &str) -> bool {
    match origin.split_once("://") {
        Some(("http" | "https", authority)) => local_host(authority),
        Some(_) => true,
        None => false,
    }
}
fn text<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|v| v.to_str().ok())
}

async fn handle(
    State(gate): State<Gate>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
    body: std::result::Result<Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    let origin = text(&headers, "origin").map(str::to_owned);
    let allowed = origin
        .as_deref()
        .filter(|o| gate.options.web || local_origin(o));
    let mut response = if origin.is_some() && allowed.is_none() {
        Problem(
            StatusCode::FORBIDDEN,
            "Turn on access from web pages in Mosaic to allow this site.".into(),
        )
        .into_response()
    } else if method == Method::OPTIONS {
        StatusCode::NO_CONTENT.into_response()
    } else {
        match body {
            Ok(body) => answer(&gate, &method, &uri, &headers, body)
                .await
                .unwrap_or_else(Problem::into_response),
            Err(e) => Problem(e.status(), e.body_text()).into_response(),
        }
    };
    if let Some(origin) = allowed.and_then(|o| HeaderValue::from_str(o).ok()) {
        let out = response.headers_mut();
        out.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, origin);
        out.insert(header::VARY, HeaderValue::from_static("origin"));
        if method == Method::OPTIONS {
            out.insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST"),
            );
            let asked = headers
                .get(header::ACCESS_CONTROL_REQUEST_HEADERS)
                .cloned()
                .unwrap_or(HeaderValue::from_static("authorization, content-type"));
            out.insert(header::ACCESS_CONTROL_ALLOW_HEADERS, asked);
            // Chromium asks before a page may reach a private address.
            out.insert(
                "access-control-allow-private-network",
                HeaderValue::from_static("true"),
            );
        }
    }
    response
}

async fn answer(
    gate: &Gate,
    method: &Method,
    uri: &Uri,
    headers: &HeaderMap,
    body: Bytes,
) -> std::result::Result<Response, Problem> {
    let o = &gate.options;
    // A remote site can point its own name at this machine. Its requests
    // still carry that name, so only local names are served.
    if !o.network && !text(headers, "host").is_some_and(local_host) {
        return refuse(StatusCode::FORBIDDEN, "Use localhost to reach this server.");
    }
    if o.guarded() {
        let given = text(headers, "authorization")
            .and_then(|v| v.strip_prefix("Bearer "))
            .or_else(|| text(headers, "x-api-key"))
            .unwrap_or_default();
        // Comparing digests keeps the check independent of the input.
        if Sha256::digest(given.trim()) != Sha256::digest(&o.key) {
            return refuse(
                StatusCode::UNAUTHORIZED,
                "Missing or wrong API key. Copy it from the Server page in Mosaic.",
            );
        }
    }
    // Some clients are given the address without /v1.
    let path = uri.path().trim_end_matches('/');
    let path = if path.starts_with("/v1/") || matches!(path, "" | "/health" | "/v1") {
        path.to_owned()
    } else {
        format!("/v1{path}")
    };
    match (method.as_str(), path.as_str()) {
        ("GET", "" | "/v1" | "/health") => Ok(axum::Json(json!({"status": "ok"})).into_response()),
        ("GET", "/v1/models") => Ok(axum::Json(models(&gate.core, o)).into_response()),
        ("POST", p) if ROUTES.contains(&p) => forward(gate, p, body).await,
        (_, p) if p == "/v1/models" || ROUTES.contains(&p) => {
            refuse(StatusCode::METHOD_NOT_ALLOWED, "Method not allowed.")
        }
        ("GET", p) if p.starts_with("/v1/models/") => {
            let name = &p["/v1/models/".len()..];
            let list = models(&gate.core, o);
            let found = list["data"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|m| m["id"] == name);
            match found {
                Some(m) => Ok(axum::Json(m).into_response()),
                None => refuse(StatusCode::NOT_FOUND, format!("No model named {name}.")),
            }
        }
        (_, p) => refuse(StatusCode::NOT_FOUND, format!("{p} is not available.")),
    }
}
fn models(core: &App, o: &Options) -> Value {
    let s = core.lock();
    let engine = s.engine.as_ref().filter(|e| e.config.is_some());
    let data = s.book.models.iter().filter_map(|m| {
        let loaded = engine.filter(|e| e.config.as_ref().is_some_and(|c| c.model == *m));
        (loaded.is_some() || o.autoload).then(|| {
            json!({
                "id": model_name(m), "object": "model", "created": 0, "owned_by": "mosaic",
                "loaded": loaded.is_some_and(|e| !e.stopped()),
                "context_length": loaded.map_or(m.limit, |e| e.ctx),
            })
        })
    });
    json!({"object": "list", "data": data.collect::<Vec<_>>()})
}

/// Wait for a usable worker, waking or loading one when allowed.
async fn engine(gate: &Gate, wanted: &str) -> std::result::Result<Engine, Problem> {
    let core = &gate.core;
    let started = Instant::now();
    let mut asked = false;
    loop {
        let step = {
            let mut s = core.lock();
            let serial = s.serial;
            let step = (|s: &mut Studio| -> Result<Option<Engine>> {
                let target = s
                    .book
                    .models
                    .iter()
                    .find(|m| model_name(m).eq_ignore_ascii_case(wanted))
                    .cloned();
                let current = s.engine.clone().filter(|e| e.config.is_some());
                let fits = current.as_ref().is_some_and(|e| {
                    let model = e.config.as_ref().map(|c| &c.model);
                    !gate.options.autoload || target.is_none() || target.as_ref() == model
                });
                if fits && let Some(e) = current {
                    if !e.stopped() {
                        return Ok(Some(e));
                    }
                    if e.sleeping() {
                        if s.job.is_none() {
                            ensure!(!asked, "The model could not wake up.");
                            s.wake(core, e)?;
                        }
                        return Ok(None);
                    }
                }
                // Loading, unloading or answering a chat.
                if s.job.is_some() {
                    return Ok(None);
                }
                ensure!(!asked, "The model could not be loaded. {}", s.failure);
                ensure!(gate.options.autoload, "No model is loaded in Mosaic.");
                let target = target
                    .or_else(|| s.recent_model())
                    .context("Add a model in Mosaic first.")?;
                // Another request may still be using the current model.
                if s.api.log.iter().any(|e| !e.done && e.status != 0) {
                    return Ok(None);
                }
                let id = target.path.to_string_lossy().into_owned();
                s.load(core, &id, None, false, false, true)?;
                Ok(None)
            })(&mut s);
            if s.serial != serial {
                asked = true;
                (core.emit)("state", s.snapshot());
            }
            step
        };
        match step {
            Ok(Some(engine)) => return Ok(engine),
            Ok(None) => (),
            Err(e) => return refuse(StatusCode::SERVICE_UNAVAILABLE, e.to_string()),
        }
        if started.elapsed() > WAIT {
            return refuse(StatusCode::SERVICE_UNAVAILABLE, "The model is still busy.");
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

/// Keep the same decoding rules as Studio's own chats.
fn adapt(body: &mut Value, path: &str, engine: &Engine, cache: bool) {
    let unified = engine.config.as_ref().is_some_and(|c| c.model.unified);
    if unified {
        body["cache_prompt"] = json!(false);
        if path == "/v1/chat/completions"
            && body.get("chat_template_kwargs").is_none()
            && body.get("reasoning_effort").is_none()
        {
            body["chat_template_kwargs"] = json!({"enable_thinking": false});
        }
    } else if body.get("cache_prompt").is_none() {
        body["cache_prompt"] = json!(cache);
    }
    if engine.dflash() {
        body["temperature"] = json!(0);
    }
}

async fn forward(gate: &Gate, path: &str, body: Bytes) -> std::result::Result<Response, Problem> {
    let Ok(mut body) = serde_json::from_slice::<Value>(&body) else {
        return refuse(
            StatusCode::BAD_REQUEST,
            "The request body is not valid JSON.",
        );
    };
    if !body.is_object() {
        return refuse(StatusCode::BAD_REQUEST, "Send a JSON object.");
    }
    let wanted = body["model"].as_str().unwrap_or_default().to_owned();
    let mut record = Record::new(&gate.core, path);
    let mut closed = gate.closed.clone();
    let stopped = || {
        Problem(
            StatusCode::SERVICE_UNAVAILABLE,
            "The server was stopped.".into(),
        )
    };
    let engine = tokio::select! {
        e = engine(gate, &wanted) => e.inspect_err(|p| record.status = p.0.as_u16())?,
        _ = closed.wait_for(|stop| *stop) => return Err(stopped()),
    };
    let cache = {
        let mut s = gate.core.lock();
        // Held until the reply ends, so a model switch waits for it.
        if let Some(e) = s.api.log.iter_mut().find(|e| e.id == record.id) {
            e.status = 200;
        }
        s.book.cache(&engine)
    };
    adapt(&mut body, path, &engine, cache);
    let sent = tokio::select! {
        r = engine.forward(path, &body) => r,
        _ = closed.wait_for(|stop| *stop) => return Err(stopped()),
    };
    let upstream = match sent {
        Ok(r) => r,
        Err(e) => {
            record.status = 502;
            let why = engine
                .exit_message()
                .map_or_else(|| e.to_string(), str::to_owned);
            return refuse(StatusCode::BAD_GATEWAY, why);
        }
    };
    let status =
        StatusCode::from_u16(upstream.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    record.status = status.as_u16();
    let kind = upstream
        .headers()
        .get("content-type")
        .and_then(|v| HeaderValue::from_bytes(v.as_bytes()).ok())
        .unwrap_or(HeaderValue::from_static("application/json"));
    // Dropping the body, for example when the client leaves, also drops the
    // upstream response. The worker then stops generating.
    let (tx, rx) = tokio::sync::mpsc::channel::<std::result::Result<Bytes, std::io::Error>>(16);
    tokio::spawn(async move {
        let mut upstream = upstream;
        loop {
            let chunk = tokio::select! {
                c = upstream.chunk() => c,
                _ = tx.closed() => break,
                _ = closed.wait_for(|stop| *stop) => break,
            };
            let item = match chunk {
                Ok(Some(chunk)) => {
                    record.read(&chunk);
                    Ok(chunk)
                }
                Ok(None) => break,
                Err(e) => Err(std::io::Error::other(e)),
            };
            let end = item.is_err();
            if tx.send(item).await.is_err() || end {
                break;
            }
        }
    });
    let mut response = Response::new(Body::from_stream(Chunks(rx)));
    *response.status_mut() = status;
    response.headers_mut().insert(header::CONTENT_TYPE, kind);
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    Ok(response)
}
struct Chunks(tokio::sync::mpsc::Receiver<std::result::Result<Bytes, std::io::Error>>);
impl futures_core::Stream for Chunks {
    type Item = std::result::Result<Bytes, std::io::Error>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

/// One line in the request list. Never holds prompts or replies.
struct Record {
    core: App,
    id: u64,
    started: Instant,
    status: u16,
    tail: Vec<u8>,
}
impl Record {
    fn new(core: &App, path: &str) -> Self {
        let id = core.update(|s, _| {
            s.api.serial += 1;
            s.last_active = Instant::now();
            s.api.log.push_back(Entry {
                id: s.api.serial,
                at: update::now(),
                route: path.to_owned(),
                status: 0,
                ms: 0,
                tokens: None,
                tps: None,
                done: false,
            });
            while s.api.log.len() > 50 && s.api.log[0].done {
                s.api.log.pop_front();
            }
            s.api.serial
        });
        Self {
            core: core.clone(),
            id,
            started: Instant::now(),
            status: 503,
            tail: vec![],
        }
    }
    // Usage arrives in the last part of a reply. Keep only that.
    fn read(&mut self, chunk: &[u8]) {
        self.tail.extend_from_slice(chunk);
        let extra = self.tail.len().saturating_sub(8192);
        self.tail.drain(..extra);
    }
}
fn last_number(text: &str, name: &str) -> Option<f64> {
    let (_, rest) = text.rsplit_once(&format!("\"{name}\":"))?;
    let rest = rest.trim_start();
    let end = rest
        .find(|c: char| !matches!(c, '0'..='9' | '.' | 'e' | 'E' | '-' | '+'))
        .unwrap_or(rest.len());
    rest[..end]
        .parse::<f64>()
        .ok()
        .filter(|n| n.is_finite() && *n > 0.)
}
impl Drop for Record {
    fn drop(&mut self) {
        let tail = String::from_utf8_lossy(&self.tail);
        let tokens = last_number(&tail, "completion_tokens")
            .or_else(|| last_number(&tail, "output_tokens"))
            .or_else(|| last_number(&tail, "predicted_n"));
        let tps = last_number(&tail, "predicted_per_second");
        let (id, status, ms) = (self.id, self.status, self.started.elapsed());
        self.core.update(|s, _| {
            s.last_active = Instant::now();
            if let Some(e) = s.api.log.iter_mut().find(|e| e.id == id) {
                e.status = status;
                e.ms = ms.as_millis() as u64;
                e.tokens = tokens.map(|n| n as u64);
                e.tps = tps;
                e.done = true;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_local_names_and_apps_pass_without_permission() {
        for host in ["localhost", "localhost:8642", "127.0.0.1:1", "[::1]:8642"] {
            assert!(local_host(host), "{host}");
        }
        for host in [
            "evil.test",
            "localhost.evil.test:80",
            "127.0.0.1.evil.test",
            "",
            "::1",
        ] {
            assert!(!local_host(host), "{host}");
        }
        assert!(local_origin("http://localhost:3000") && local_origin("app://obsidian.md"));
        assert!(!local_origin("https://evil.test") && !local_origin("null"));
    }
    #[test]
    fn reads_usage_from_the_end_of_a_reply() {
        let text = r#"{"usage":{"completion_tokens":3}} {"usage":{"completion_tokens": 42,"x":1},"timings":{"predicted_per_second":51.25}}"#;
        assert_eq!(last_number(text, "completion_tokens"), Some(42.));
        assert_eq!(last_number(text, "predicted_per_second"), Some(51.25));
        assert_eq!(last_number(text, "missing"), None);
    }
    #[test]
    fn names_are_stable_identifiers() {
        let m = Model {
            name: "Qwen2.5 0.5B  Instruct (Q4_K_M)".into(),
            ..Model::default()
        };
        assert_eq!(model_name(&m), "qwen2.5-0.5b-instruct-q4-k-m");
    }
}
