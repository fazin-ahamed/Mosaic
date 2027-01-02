use super::*;
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
};

type Log = Arc<Mutex<Vec<(String, Value)>>>;
fn studio(home: &Path) -> (App, Log) {
    let log = Log::default();
    let sink = log.clone();
    let core = Core::new(
        Handle::current(),
        home.into(),
        Book::default(),
        move |name, v| sink.lock().unwrap().push((name.into(), v)),
    );
    (core, log)
}
fn events(log: &Log, name: &str) -> Vec<Value> {
    let log = log.lock().unwrap();
    log.iter()
        .filter(|(n, _)| n == name)
        .map(|(_, v)| v.clone())
        .collect()
}
/// A local OpenAI-compatible server with one scripted reply per chat request.
/// An empty reply never finishes.
fn serve(replies: Vec<String>) -> u16 {
    let sock = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = sock.local_addr().unwrap().port();
    std::thread::spawn(move || {
        let mut replies = replies.into_iter();
        let mut open = vec![];
        for stream in sock.incoming() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let (mut first, mut line, mut len) = (String::new(), String::new(), 0);
            reader.read_line(&mut first).unwrap();
            while reader.read_line(&mut line).unwrap() > 2 {
                if let Some(n) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = n.trim().parse().unwrap();
                }
                line.clear();
            }
            reader.read_exact(&mut vec![0; len]).unwrap();
            let body = if first.contains("/v1/models") {
                r#"{"data":[{"id":"test"}]}"#.to_owned()
            } else {
                let text = replies.next().unwrap_or_default();
                let chunk = |v: Value| format!("data: {v}\n\n");
                let mut body = String::new();
                for part in text.split_inclusive(' ') {
                    body += &chunk(json!({"choices":[{"delta":{"content":part}}]}));
                }
                if text.is_empty() {
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Length: 999\r\n\r\n{}",
                        chunk(json!({"choices":[{"delta":{"content":"partial"}}]}))
                    )
                    .unwrap();
                    open.push(stream);
                    continue;
                }
                body += &chunk(json!({"choices":[{"delta":{},"finish_reason":"stop"}]}));
                body + "data: [DONE]\n\n"
            };
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        }
    });
    port
}
async fn until(core: &App, what: impl Fn(&Studio) -> bool) {
    for _ in 0..500 {
        if what(&core.lock()) {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("timed out: {}", core.lock().snapshot());
}
async fn connected(home: &Path, replies: &[&str]) -> (App, Log, u64) {
    let (core, log) = studio(home);
    let port = serve(replies.iter().map(|s| s.to_string()).collect());
    core.update(|s, c| s.connect(c, port)).unwrap();
    until(&core, |s| !s.servers.is_empty()).await;
    core.update(|s, c| s.use_server(c, 0)).unwrap();
    let id = core.update(|s, _| s.new_thread());
    (core, log, id)
}
fn call(tool: &str, input: &str, text: &str) -> String {
    json!({"tool": tool, "input": input, "text": text}).to_string()
}
fn status(s: &Studio, id: u64) -> String {
    let t = s.book.threads.iter().find(|t| t.id == id).unwrap();
    t.turns.last().map(|t| t.status.clone()).unwrap_or_default()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn streams_in_order_then_stores_the_reply() {
    let home = tempfile::tempdir().unwrap();
    let (core, log, id) = connected(home.path(), &["caf\u{e9} \u{1f600} done", "again"]).await;
    let sent = core.update(|s, c| s.send(c, id, "  hi  ", false)).unwrap();
    assert_eq!(sent, Sent::Queued);
    until(&core, |s| status(s, id) == "Done").await;
    // Offsets are UTF-16, so the page can place each piece exactly.
    let mut text: Vec<u16> = vec![];
    for d in events(&log, "delta") {
        assert_eq!(d["at"], text.len());
        text.extend(d["text"].as_str().unwrap().encode_utf16());
    }
    assert_eq!(
        String::from_utf16(&text).unwrap(),
        "caf\u{e9} \u{1f600} done"
    );
    let view = core.lock().thread_view(id).unwrap();
    assert_eq!(view["turns"][0]["question"], "hi");
    assert_eq!(view["turns"][0]["reply"], "caf\u{e9} \u{1f600} done");
    assert_eq!(view["title"], "hi");
    // Retry replaces the last turn instead of adding one.
    core.update(|s, c| s.retry(c, id)).unwrap();
    until(&core, |s| status(s, id) == "Done").await;
    let view = core.lock().thread_view(id).unwrap();
    assert_eq!(view["turns"].as_array().unwrap().len(), 1);
    assert_eq!(view["turns"][0]["reply"], "again");
    let saved = Book::open(home.path()).unwrap();
    assert_eq!(saved.threads[0].turns[0].reply, "again");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stop_keeps_partial_text_and_pauses_the_queue() {
    let home = tempfile::tempdir().unwrap();
    let (core, log, id) = connected(home.path(), &["", "second"]).await;
    core.update(|s, c| s.send(c, id, "one", false)).unwrap();
    core.update(|s, c| s.send(c, id, "two", false)).unwrap();
    until(&core, |_| !events(&log, "delta").is_empty()).await;
    assert_eq!(core.lock().snapshot()["queue"][0]["text"], "two");
    core.update(|s, c| s.stop(c));
    {
        let s = core.lock();
        assert_eq!(status(&s, id), "Stopped");
        assert_eq!(s.book.threads[0].last().reply, "partial");
        assert_eq!(s.queue.len(), 1);
    }
    // Leaving the app keeps the unsent text in its chat.
    core.shutdown();
    let saved = Book::open(home.path()).unwrap();
    assert_eq!(saved.threads[0].last().question, "two");
    assert_eq!(saved.threads[0].last().status, "Unsent");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn writes_wait_for_approval_and_can_be_undone() {
    let home = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    let file = project.path().join("note.txt");
    std::fs::write(&file, "before").unwrap();
    let write = call("write", "note.txt", "after");
    let answer = call("answer", "", "Saved.");
    let (core, _log, id) = connected(home.path(), &[&write, &write, &answer]).await;
    core.update(|s, c| s.set_project(c, id, project.path().into()))
        .unwrap();

    core.update(|s, c| s.send(c, id, "edit it", false)).unwrap();
    until(&core, |s| status(s, id) == "Needs you").await;
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "before");
    assert!(core.update(|s, c| s.set_mode(c, id, "full")).is_err());
    core.update(|s, c| s.decide(c, id, false)).unwrap();
    assert_eq!(status(&core.lock(), id), "Declined");
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "before");

    core.update(|s, c| s.send(c, id, "edit it", false)).unwrap();
    until(&core, |s| status(s, id) == "Needs you").await;
    core.update(|s, c| s.decide(c, id, true)).unwrap();
    until(&core, |s| status(s, id) == "Done").await;
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "after");
    assert!(core.update(|s, c| s.retry(c, id)).is_err());
    core.update(|s, c| s.undo(c, id, 1)).unwrap();
    assert_eq!(std::fs::read_to_string(&file).unwrap(), "before");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_chat_is_not_shared_with_another_server_without_consent() {
    let home = tempfile::tempdir().unwrap();
    let (core, _log, id) = connected(home.path(), &["ok"]).await;
    core.update(|s, c| s.send(c, id, "hi", false)).unwrap();
    until(&core, |s| status(s, id) == "Done").await;
    let port = serve(vec!["other".into()]);
    core.update(|s, c| s.connect(c, port)).unwrap();
    until(&core, |s| !s.servers.is_empty()).await;
    core.update(|s, c| s.use_server(c, 0)).unwrap();
    let asked = core.update(|s, c| s.send(c, id, "more", false)).unwrap();
    assert_eq!(asked, Sent::ConfirmServer);
    assert!(core.update(|s, c| s.retry(c, id)).is_err());
    assert_eq!(core.lock().book.threads[0].turns.len(), 1);
    core.update(|s, c| s.send(c, id, "more", true)).unwrap();
    until(&core, |s| status(s, id) == "Done").await;
}

#[tokio::test]
async fn deleting_and_reusing_chats_keeps_ids_stable() {
    let home = tempfile::tempdir().unwrap();
    let (core, _log) = studio(home.path());
    let first = core.update(|s, _| s.new_thread());
    assert_eq!(core.update(|s, _| s.new_thread()), first);
    core.save_draft(first, "text".into());
    let second = core.update(|s, _| s.new_thread());
    assert_ne!(first, second);
    core.update(|s, c| s.delete_thread(c, first)).unwrap();
    assert!(core.lock().thread_view(first).is_err());
    assert!(core.lock().thread_view(second).is_ok());
    assert_eq!(
        core.update(|s, c| s.send(c, second, "hi", false)).unwrap(),
        Sent::NoModel
    );
}

fn unified() -> Model {
    Model {
        path: std::env::temp_dir().join("absent-00001-of-00002.gguf"),
        name: "qwen4".into(),
        unified: true,
        files: 2,
        bytes: 34 << 30,
        limit: 262144,
        ..Model::default()
    }
}
#[tokio::test]
async fn setup_only_offers_valid_choices() {
    let home = tempfile::tempdir().unwrap();
    let (core, _log) = studio(home.path());
    let mut s = core.lock();
    s.device = Device {
        total: 32 << 30,
        free: 20 << 30,
        ..Device::default()
    };
    s.book.insert(unified());
    let id = unified().path.to_string_lossy().into_owned();
    let long = Choice {
        ctx: crate::mosaic::LONG,
        gpu: true,
        goal: Goal::Speed,
        automatic: true,
    };
    let v = s.setup_view(&id, Some(long)).unwrap();
    assert_eq!(v["choice"]["goal"], "balanced");
    assert_eq!(v["contexts"][0], 8192);
    assert!(
        v["banks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|b| b["kind"] == "ram")
    );
    assert_ne!(v["status"], "fits");
    for c in v["contexts"].as_array().unwrap() {
        let ctx = c.as_u64().unwrap() as u32;
        for goal in [Goal::Balanced, Goal::Speed, Goal::Desktop, Goal::DFlash] {
            let v = s
                .setup_view(&id, Some(Choice { ctx, goal, ..long }))
                .unwrap();
            let goals = v["goals"].as_array().unwrap();
            assert!(goals.iter().any(|g| g["id"] == v["choice"]["goal"]), "{v}");
        }
    }
    assert!(s.setup_view("missing", None).is_err());
}

struct Client {
    http: reqwest::Client,
    base: String,
}
impl Client {
    async fn send(
        &self,
        path: &str,
        body: Option<Value>,
        headers: &[(&str, &str)],
    ) -> (u16, Value) {
        let url = format!("{}{path}", self.base);
        let mut r = match body {
            Some(body) => self.http.post(url).json(&body),
            None => self.http.get(url),
        };
        for (k, v) in headers {
            r = r.header(*k, *v);
        }
        let r = r.send().await.unwrap();
        let status = r.status().as_u16();
        let text = r.text().await.unwrap();
        (
            status,
            serde_json::from_str(&text).unwrap_or(Value::String(text)),
        )
    }
}
/// Studio with a fake worker behind the public server.
async fn public(
    home: &Path,
    replies: &[&str],
    change: impl FnOnce(&mut api::Options),
) -> (App, Client) {
    let (core, _log) = studio(home);
    let port = serve(replies.iter().map(|s| s.to_string()).collect());
    let worker = Engine::connect(port).await.unwrap().remove(0);
    let free = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    core.update(|s, c| {
        s.book.insert(unified());
        s.engine = Some(worker.managed(unified()));
        s.book.server = api::Options {
            on: true,
            port: free,
            autoload: false,
            ..Default::default()
        };
        change(&mut s.book.server);
        s.restart_api(c);
    });
    until(&core, |s| !s.api_view()["starting"].as_bool().unwrap()).await;
    assert_eq!(core.lock().api_view()["error"], Value::Null);
    let http = reqwest::Client::builder().no_proxy().build().unwrap();
    (
        core,
        Client {
            http,
            base: format!("http://127.0.0.1:{free}"),
        },
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn other_apps_can_use_the_loaded_model() {
    let home = tempfile::tempdir().unwrap();
    let (core, client) = public(home.path(), &["hello there", ""], |_| ()).await;
    let (status, list) = client.send("/v1/models", None, &[]).await;
    assert_eq!(
        (status, &list["data"][0]["id"]),
        (200, &json!("qwen4-35b-a3b"))
    );
    assert_eq!(list["data"][0]["loaded"], true);
    let ask = json!({"model": "anything", "messages": [{"role": "user", "content": "hi"}], "stream": true});
    let (status, text) = client
        .send("/v1/chat/completions", Some(ask.clone()), &[])
        .await;
    assert_eq!(status, 200);
    let text = text.as_str().unwrap();
    assert!(
        text.contains("hello ") && text.ends_with("data: [DONE]\n\n"),
        "{text}"
    );
    until(&core, |s| s.api.active() == 0).await;
    assert_eq!(core.lock().api_view()["log"][0]["status"], 200);
    assert!(!core.lock().snapshot().to_string().contains("hello there"));

    assert_eq!(client.send("/v1/images", Some(json!({})), &[]).await.0, 404);
    assert_eq!(client.send("/v1/completions", None, &[]).await.0, 405);
    assert_eq!(
        client
            .send("/v1/completions", Some(json!([1])), &[])
            .await
            .0,
        400
    );
    // A page on the web is refused, and so is a name pointed at this machine.
    let web = [("origin", "https://evil.test")];
    assert_eq!(client.send("/v1/models", None, &web).await.0, 403);
    assert_eq!(
        client
            .send("/v1/models", None, &[("host", "evil.test")])
            .await
            .0,
        403
    );
    assert_eq!(
        client
            .send("/v1/models", None, &[("origin", "http://localhost:5173")])
            .await
            .0,
        200
    );

    // A reply in progress protects the model, and stopping the server ends it.
    let (http, url) = (
        client.http.clone(),
        format!("{}/v1/chat/completions", client.base),
    );
    let reading =
        tokio::spawn(async move { http.post(url).json(&ask).send().await?.bytes().await });
    until(&core, |s| s.api.active() == 1).await;
    assert!(core.update(|s, c| s.unload(c)).is_err());
    core.update(|s, c| {
        s.book.server.on = false;
        s.restart_api(c);
    });
    let _ = tokio::time::timeout(Duration::from_secs(5), reading)
        .await
        .expect("still open");
    until(&core, |s| s.api.active() == 0).await;
    assert!(
        client
            .http
            .get(format!("{}/health", client.base))
            .send()
            .await
            .is_err()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_server_checks_its_key_and_reports_a_missing_model() {
    let home = tempfile::tempdir().unwrap();
    let (core, client) = public(home.path(), &["ok"], |o| o.require_key = true).await;
    let key = core.lock().book.server.key.clone();
    assert!(key.starts_with("sk-mosaic-") && key.len() > 40);
    assert_eq!(client.send("/v1/models", None, &[]).await.0, 401);
    assert_eq!(
        client
            .send("/v1/models", None, &[("authorization", "Bearer no")])
            .await
            .0,
        401
    );
    let bearer = format!("Bearer {key}");
    assert_eq!(
        client
            .send("/v1/models", None, &[("authorization", &bearer)])
            .await
            .0,
        200
    );
    assert_eq!(
        client.send("/models", None, &[("x-api-key", &key)]).await.0,
        200
    );
    core.update(|s, _| s.engine = None);
    let (status, body) = client
        .send(
            "/v1/completions",
            Some(json!({"prompt": "a"})),
            &[("authorization", &bearer)],
        )
        .await;
    assert_eq!(status, 503);
    assert_eq!(body["error"]["message"], "No model is loaded in Mosaic.");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_taken_port_is_reported() {
    let home = tempfile::tempdir().unwrap();
    let (core, _log) = studio(home.path());
    let taken = TcpListener::bind("127.0.0.1:0").unwrap();
    core.update(|s, c| {
        s.book.server.on = true;
        s.book.server.port = taken.local_addr().unwrap().port();
        s.restart_api(c);
    });
    until(&core, |s| s.api_view()["error"].is_string()).await;
    assert_eq!(core.lock().api_view()["running"], false);
}
