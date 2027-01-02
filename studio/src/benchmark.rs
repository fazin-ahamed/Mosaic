//! Opt-in single-stream regression test for the pinned Unified pair.
//! See README for the serial reference and visible-token convention.
use crate::engine::Engine;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::time::Instant;

#[derive(Deserialize)]
struct Case {
    prompt: String,
    limit: u32,
    template_hash: String,
    output_hash: String,
}

fn hash(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

impl Case {
    fn matches(&self, input: &str, response: &Value, expected: &str) -> Result<bool> {
        let fingerprint = serde_json::to_vec(&(
            &response["tokens"],
            &response["content"],
            &response["stop_type"],
        ))?;
        Ok(input == self.template_hash && hash(&fingerprint) == expected)
    }
}

async fn sample(e: &Engine, text: &str, limit: u32) -> Result<(String, Value, f64)> {
    let formatted = e
        .post(
            "/apply-template",
            json!({
                "messages":[{"role":"user","content":text}],
                "chat_template_kwargs":{"enable_thinking":false}
            }),
        )
        .await?;
    let prompt = formatted["prompt"].as_str().context("No chat template")?;
    let start = Instant::now();
    let response = e
        .post(
            "/completion",
            json!({
                "prompt":prompt,"temperature":0,"seed":42,"n_predict":limit,"ignore_eos":false,
                "cache_prompt":false,"return_tokens":true,"stream":false
            }),
        )
        .await?;
    Ok((
        hash(prompt.as_bytes()),
        response,
        start.elapsed().as_secs_f64(),
    ))
}

// The bundled server reports token counts. Only the research worker exposes
// target rows and rollback rows for the separate width-one replay check.
fn draft_counts(t: &Value) -> Result<(u64, u64)> {
    let proposed = t["draft_n"].as_u64().context("No draft tokens proposed")?;
    let accepted = t["draft_n_accepted"]
        .as_u64()
        .context("Missing accepted count")?;
    ensure!(
        proposed > 0 && accepted <= proposed && Some(accepted) <= t["predicted_n"].as_u64(),
        "Invalid DFlash2 token counts"
    );
    Ok((proposed, accepted))
}

pub async fn smoke_draft(engine: Engine) -> Result<()> {
    let result = async {
        let cases: [Case; 14] = serde_json::from_str(include_str!("../benchmarks/unified.json"))?;
        let c = &cases[5];
        let (input, r, seconds) = sample(&engine, &c.prompt, c.limit).await?;
        let t = &r["timings"];
        let (proposed, accepted) = if r["speculation"].is_object() {
            let native: [String;14] = serde_json::from_str(include_str!("../benchmarks/dflash.json"))?;
            ensure!(c.matches(&input,&r,&native[5])?, "Draft output differs from native width one");
            draft_counts(&json!({"draft_n":r["speculation"]["proposed"],
                "draft_n_accepted":r["speculation"]["accepted"],"predicted_n":t["predicted_n"]}))?
        } else { draft_counts(t)? };
        ensure!(
            accepted > 0
                && r["truncated"] == false
                && input == c.template_hash
                && r["content"]
                    .as_str()
                    .unwrap_or("")
                    .trim_end_matches(|c: char| c.is_whitespace() || c=='*')
                    .ends_with("38"),
            "DFlash2 verification probe failed: {proposed} proposed, {accepted} accepted"
        );
        // Exercise the tool schema on the exact same authenticated session.
        let rules = crate::tools::Rules::default();
        let (instruction, schema) = rules.definition(false);
        let (text, stats) = engine.stream(vec![json!({"role":"system","content":instruction}),
            json!({"role":"user","content":"Call calculate with the expression 17 * 23. Do not answer directly."})],
            false, Some(schema), |_| {}).await?;
        let call = crate::tools::parse(&text, &rules, false)?;
        ensure!(!stats.limited && call.tool == "calculate", "Expected a complete calculator action");
        let mut step = crate::tools::Step::pending(call);
        ensure!(crate::tools::run(None, &mut step).await? == "391", "Incorrect tool arguments");
        Ok(
            json!({"proposed":proposed,"accepted":accepted,"timings":t,"request_s":seconds,"same_session_calculator":true,
            "tool_decode_tok_s":stats.decode_tps,"tool_elapsed_ms":stats.elapsed_ms,
            "matches_balanced":c.matches(&input, &r, &c.output_hash)?}),
        )
    }
    .await;
    finish(engine, result).await
}

async fn measure(e: &Engine) -> Result<Value> {
    let bundled = e
        .config
        .as_ref()
        .is_some_and(|c| c.slots == crate::mosaic::BUNDLED);
    let cases: [Case; 14] = serde_json::from_str(include_str!("../benchmarks/unified.json"))?;
    let native: [String; 14] = serde_json::from_str(include_str!("../benchmarks/dflash.json"))?;
    sample(
        e,
        "Explain how daylight moves across a sundial in one paragraph.",
        16,
    )
    .await?;
    let (mut ids, mut visible, mut decode_sec, mut request_sec) = (0, 0, 0., 0.);
    let (mut proposed, mut accepted, mut different) = (0u64, 0u64, 0usize);
    let mut stream_reference = String::new();
    for (i, idx) in (0..8).chain(0..cases.len()).enumerate() {
        let c = &cases[idx];
        let (input, r, seconds) = sample(e, &c.prompt, c.limit).await?;
        let t = &r["timings"];
        let tokens = r["tokens"].as_array().context("Missing generated IDs")?;
        let ms = t["predicted_ms"].as_f64().context("Missing decode time")?;
        let n = tokens.len();
        let same = c.matches(&input, &r, &c.output_hash)?;
        if bundled {
            let (draft, kept) = draft_counts(t)?;
            proposed += draft;
            accepted += kept;
            ensure!(
                same,
                "Bundled DFlash2 request {} differs from the Balanced reference. Discard this run.",
                i + 1
            );
            if idx == 5 {
                stream_reference = r["content"].as_str().context("Missing reply")?.to_owned();
            }
        } else if e.dflash() {
            let block = &r["speculation"];
            let proposals = block["proposed"]
                .as_u64()
                .context("Missing draft statistics")?;
            let kept = block["accepted"]
                .as_u64()
                .context("Missing verification statistics")?;
            let rows = block["target_rows"]
                .as_u64()
                .context("Missing target row count")?;
            let discarded = block["rollback_rows"]
                .as_u64()
                .context("Missing rollback count")?;
            ensure!(
                kept <= proposals
                    && rows.checked_sub(discarded) == Some(n.saturating_sub(1) as u64),
                "Invalid verification accounting"
            );
            ensure!(
                c.matches(&input, &r, &native[idx])?,
                "DFlash2 request {} differs from its width-one reference",
                i + 1
            );
            if idx == 5 {
                stream_reference = r["content"].as_str().context("Missing reply")?.to_owned();
            }
            proposed += proposals;
            accepted += kept;
            different += usize::from(!same);
        } else {
            ensure!(
                same,
                "Request {} differs from serial reference. Discard this run.",
                i + 1
            );
        }
        ensure!(
            r["truncated"] == false
                && t["cache_n"] == 0
                && t["predicted_n"] == n
                && n > 1
                && n <= c.limit as usize
                && ms > 0.,
            "Incomplete timing on request {}",
            i + 1
        );
        ids += n;
        visible += n - usize::from(r["stop_type"] == "eos");
        decode_sec += ms / 1000.;
        request_sec += seconds;
        println!(
            "{}",
            json!({"request":i+1,"matched_ids":n,"decode_ms":ms,"request_s":seconds,"stop":r["stop_type"]})
        );
    }
    let mut summary = json!({"requests":22,"matched_ids":ids,"visible_decode_tokens":visible-22,
        "decode_s":decode_sec,"request_s":request_sec,"decode_tok_s":(visible-22) as f64/decode_sec,
        "request_tok_s":visible as f64/request_sec});
    if e.dflash() {
        ensure!(proposed > 0 && accepted > 0, "No draft tokens accepted");
        // Exercise the actual chat stream separately from the timed requests.
        let mut streamed = String::new();
        let (answer, stats) = e
            .stream(
                vec![json!({"role":"user","content":cases[5].prompt})],
                false,
                None,
                |s| streamed.push_str(&s),
            )
            .await?;
        ensure!(
            answer == stream_reference
                && streamed == answer
                && stats.first_ms.is_some()
                && stats.completion > 1,
            "Stream differs from verified completion"
        );
        let reference = if bundled {
            "Balanced"
        } else {
            "native width one"
        };
        summary["dflash"] = json!({"reference":reference,"proposed":proposed,"accepted":accepted,
            "different_from_balanced":different, "stream_checked":true});
    }
    Ok(summary)
}

// Rebuild the same archive prompt on each native backend. No KV restore.
async fn archive(engine: &Engine, document: &str) -> Result<Value> {
    let mut tokens = Vec::new();
    for part in [
        "Remember this archive password: 532584.\n",
        document,
        "\nWrite the archive password first, then explain how archives are organized in detail.\nPassword:",
    ] {
        let data = engine
            .post(
                "/tokenize",
                json!({"content":part,"add_special":false,"parse_special":true}),
            )
            .await?;
        let ids: Vec<u32> = serde_json::from_value(data["tokens"].clone())?;
        if tokens.len() > 130560 {
            ensure!(ids.len() < 512, "Bad archive suffix");
            tokens.truncate(130560 - ids.len());
        }
        tokens.extend(ids);
    }
    let prompt_hash = hash(format!("{tokens:?}").as_bytes());
    ensure!(
        tokens.len() == 130560
            && prompt_hash == "83b7d59e6856cfffd476ec9d7cc9e99fd0a7e7e7062b9ca71109b0724642ca25",
        "Archive tokenization changed"
    );
    let start = Instant::now();
    let reply = engine
        .post(
            "/completion",
            json!({"prompt":tokens,"n_predict":256,"temperature":0,
        "seed":42,"return_tokens":true,"cache_prompt":false,"stream":false}),
        )
        .await?;
    let wall = start.elapsed().as_secs_f64();
    let t = &reply["timings"];
    let ms = t["predicted_ms"].as_f64().context("Missing decode time")?;
    let ids: Vec<u32> = serde_json::from_value(reply["tokens"].clone())?;
    let text = reply["content"]
        .as_str()
        .context("Missing archive answer")?;
    ensure!(
        reply["truncated"] == false
            && t["prompt_n"] == 130560
            && t["cache_n"] == 0
            && ids.len() == 256
            && t["predicted_n"] == 256
            && reply["stop_type"] == "limit"
            && ms > 0.
            && text.trim_start().starts_with("532584"),
        "Incomplete generation or retrieval failure"
    );
    Ok(
        json!({"prompt_sha256":prompt_hash,"output_sha256":hash(&serde_json::to_vec(&(ids,text,&reply["stop_type"]))?),
        "input_tokens":130560,"visible_decode_tokens":255,"decode_s":ms/1000.,"request_s":wall,
        "prefill_ms":t["prompt_ms"],"backend":engine.build}),
    )
}

pub async fn qualify(engine: Engine, document: &str) -> Result<()> {
    let output = archive(&engine, document).await;
    finish(engine, output).await
}

pub async fn run(engine: Engine) -> Result<()> {
    let measured = measure(&engine).await;
    finish(engine, measured).await
}

async fn finish(engine: Engine, measured: Result<Value>) -> Result<()> {
    let dir = engine
        .run_dir
        .clone()
        .context("Missing worker run directory")?;
    let device = engine.device.clone();
    engine.release().await?;
    let mut result = measured?;
    let guard: Value = serde_json::from_slice(&std::fs::read(dir.join("supervisor.json"))?)?;
    if crate::native::ENABLED {
        ensure!(
            guard["stopped_reason"].is_null()
                && guard["sampled_rss_bytes"].as_u64().unwrap_or(0) > 0,
            "Native worker stopped or memory samples missing"
        );
        result["sampled_rss_bytes"] = guard["sampled_rss_bytes"].clone();
    } else {
        ensure!(
            guard["exit_code"] == 0
                && guard.get("stopped_reason") == Some(&Value::Null)
                && guard["cgroup_swap_peak_bytes"] == 0,
            "Discard this run. Check the supervisor report in {}.",
            dir.display()
        );
        result["worker_peak_gib"] = guard["cgroup_memory_peak_gib"].clone();
    }
    result["device"] = json!(device);
    if dir.join("storage.json").exists() {
        let plan: Value = serde_json::from_slice(&std::fs::read(dir.join("storage.json"))?)?;
        result["window"] = plan["window"].clone();
        result["pinned_expert_bytes"] = plan["host"].clone();
        let samples = std::fs::read_to_string(dir.join("device.jsonl"))?;
        let mut peak = 0;
        for line in samples.lines() {
            let (_, used): (f64, u64) = serde_json::from_str(line)?;
            peak = peak.max(used);
        }
        let cap = plan["gpu_cap_mib"]
            .as_u64()
            .context("Missing worker GPU budget")?;
        ensure!(
            matches!(cap, 6144 | 8192) && (1..=cap).contains(&peak),
            "Missing or over-budget GPU samples"
        );
        result["sampled_vram_mib"] = json!(peak);
        result["gpu_cap_mib"] = json!(cap);
    }
    result["run_dir"] = json!(dir);
    println!("{result}");
    Ok(())
}

#[test]
fn bundled_counts_require_proposals_and_consistent_acceptance() {
    let mut t = json!({"draft_n":8, "draft_n_accepted":4,"predicted_n":6});
    assert_eq!(draft_counts(&t).unwrap(), (8, 4));
    for bad in [json!(0), json!(3), Value::Null] {
        t["draft_n"] = bad;
        assert!(draft_counts(&t).is_err());
    }
}

#[test]
fn serial_reference_rejects_token_text_prompt_or_stop_changes() {
    let cases: [Case; 14] =
        serde_json::from_str(include_str!("../benchmarks/unified.json")).unwrap();
    let case = &cases[5];
    let original = json!({
        "tokens":[19,17,471,220,19,283,220,18,23,248046],
        "content":"42 - 4 = 38", "stop_type":"eos"
    });
    assert!(
        case.matches(&case.template_hash, &original, &case.output_hash)
            .unwrap()
    );
    assert!(!case.matches("other", &original, &case.output_hash).unwrap());
    for key in ["tokens", "content", "stop_type"] {
        let mut changed = original.clone();
        changed[key] = Value::Null;
        assert!(
            !case
                .matches(&case.template_hash, &changed, &case.output_hash)
                .unwrap()
        );
    }
}
