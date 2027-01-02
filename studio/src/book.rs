use crate::{
    engine::{Engine, Trial},
    model::Model,
    tools::{Rules, Step},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Default, Serialize, Deserialize)]
pub struct Book {
    #[serde(default)]
    pub updates: crate::update::Preferences,
    #[serde(default)]
    pub ram_limit_gib: u32,
    #[serde(default)]
    pub more_vram: bool,
    #[serde(default)]
    pub windows_backend: crate::native::WindowsBackend,
    #[serde(default)]
    pub server: crate::app::api::Options,
    // The model loaded last. The local server falls back to it.
    #[serde(default)]
    pub recent: PathBuf,
    pub models: Vec<Model>,
    pub threads: Vec<Thread>,
    pub trials: Vec<Trial>,
    // "system", "light" or "dark". Older libraries only recorded `light`.
    #[serde(default)]
    pub theme: String,
    pub light: bool,
    pub no_motion: bool,
    pub folded: bool,
}
#[derive(Default, Serialize, Deserialize)]
pub struct Thread {
    // Stable while threads are added and deleted. Assigned on open.
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub updated: u64,
    #[serde(skip)]
    pub rev: u64,
    pub agent: bool,
    pub project: Option<PathBuf>,
    pub rules: Rules,
    pub turns: Vec<Turn>,
    pub draft: String,
    pub identity: String,
    pub usage: u64,
}
#[derive(Default, Serialize, Deserialize)]
pub struct Turn {
    #[serde(default)]
    pub stats: Option<crate::engine::Stats>,
    pub question: String,
    pub reply: String,
    pub steps: Vec<Step>,
    pub status: String,
    pub model: String,
}
impl Book {
    pub fn open(home: &Path) -> Result<Self> {
        let path = home.join("library.json");
        if !path.try_exists()? {
            return Ok(Self {
                theme: "system".into(),
                ..Self::default()
            });
        }
        let mut data: Self =
            serde_json::from_reader(std::io::BufReader::new(fs::File::open(path)?))?;
        if !matches!(data.theme.as_str(), "system" | "light" | "dark") {
            data.theme = if data.light { "light" } else { "dark" }.into();
        }
        let mut next = data.threads.iter().map(|t| t.id).max().unwrap_or(0);
        for thread in &mut data.threads {
            if thread.id == 0 {
                next += 1;
                thread.id = next;
            }
            if let Some(turn) = thread.turns.last_mut()
                && matches!(turn.status.as_str(), "Working" | "Needs you")
            {
                turn.status = "Interrupted".into();
                if let Some(s) = turn.steps.last_mut().filter(|s| s.output.is_empty()) {
                    s.output = "Interrupted. Check the file before retrying.".into();
                }
            }
        }
        Ok(data)
    }
    pub fn save(&self, home: &Path) -> Result<()> {
        let mut next = tempfile::NamedTempFile::new_in(home)?;
        let mut writer = std::io::BufWriter::new(&mut next);
        serde_json::to_writer(&mut writer, self)?;
        std::io::Write::flush(&mut writer)?;
        drop(writer);
        next.as_file().sync_all()?;
        next.persist(home.join("library.json"))?;
        Ok(())
    }
    pub fn cache(&self, e: &Engine) -> bool {
        self.trials
            .iter()
            .rev()
            .find(|t| {
                Some(&t.config) == e.config.as_ref() && t.build == e.build && t.device == e.device
            })
            .is_some_and(|t| t.cache)
    }
    pub fn thread(&mut self, id: u64) -> Result<&mut Thread> {
        self.threads
            .iter_mut()
            .find(|t| t.id == id)
            .context("This chat no longer exists.")
    }
    pub fn add_thread(&mut self) -> u64 {
        let id = self.threads.iter().map(|t| t.id).max().unwrap_or(0) + 1;
        self.threads.push(Thread {
            id,
            updated: crate::update::now(),
            ..Thread::default()
        });
        id
    }
    pub fn insert(&mut self, m: Model) -> usize {
        if let Some(i) = self.models.iter().position(|old| old.path == m.path) {
            self.models[i] = m;
            i
        } else {
            self.models.push(m);
            self.models.len() - 1
        }
    }
}
#[cfg(test)]
#[test]
fn windows_backend_migrates_and_round_trips() {
    use crate::native::WindowsBackend;
    let mut saved = serde_json::to_value(Book::default()).unwrap();
    saved.as_object_mut().unwrap().remove("windows_backend");
    saved.as_object_mut().unwrap().remove("ram_limit_gib");
    let mut book: Book = serde_json::from_value(saved).unwrap();
    assert_eq!(book.ram_limit_gib, 0);
    book.ram_limit_gib = 4;
    assert_eq!(book.windows_backend, WindowsBackend::Auto);
    book.windows_backend = WindowsBackend::Vulkan;
    let saved = serde_json::to_value(&book).unwrap();
    assert_eq!(
        serde_json::from_value::<Book>(saved).unwrap().ram_limit_gib,
        4
    );
    let saved = serde_json::to_vec(&book).unwrap();
    assert_eq!(
        serde_json::from_slice::<Book>(&saved)
            .unwrap()
            .windows_backend,
        WindowsBackend::Vulkan
    );
}

impl Thread {
    pub fn title(&self) -> String {
        if !self.name.is_empty() {
            return self.name.clone();
        }
        // "Hi" says nothing about a chat. Use the first real message.
        self.turns
            .iter()
            .find(|t| t.question.split_whitespace().nth(2).is_some())
            .or(self.turns.first())
            .map(|t| {
                t.question
                    .lines()
                    .next()
                    .unwrap_or_default()
                    .chars()
                    .take(64)
                    .collect()
            })
            .unwrap_or_else(|| {
                if self.agent {
                    "New task".into()
                } else {
                    "New chat".into()
                }
            })
    }
    pub fn last(&self) -> &Turn {
        self.turns.last().unwrap()
    }
    pub fn current(&mut self) -> &mut Turn {
        self.turns.last_mut().unwrap()
    }
    pub fn waiting(&self) -> bool {
        self.turns.last().is_some_and(|t| t.status == "Needs you")
    }
    pub fn prompt(&self) -> Result<(Vec<Value>, Option<Value>)> {
        ensure!(!self.turns.is_empty(), "Empty thread");
        let mut system = format!(
            "Mosaic Studio on {} ({}). Use commands and paths appropriate to this operating system. ",
            std::env::consts::OS,
            std::env::consts::ARCH
        );
        let schema = if self.agent {
            let (text, schema) = self.rules.definition(self.project.is_some());
            system.push_str(&text);
            Some(schema)
        } else {
            None
        };
        let mut messages = vec![json!({"role":"system","content":system})];
        for turn in &self.turns {
            if matches!(turn.status.as_str(), "Undone" | "Unsent") {
                continue;
            }
            messages.push(json!({"role":"user","content":turn.question}));
            for step in &turn.steps {
                if step.stale {
                    continue;
                }
                let action = serde_json::to_string(&step.call)?;
                let snippet = step.output.chars().take(1800).collect::<String>();
                let suffix = if step.output.len() > snippet.len() {
                    " (excerpt, full result in thread)"
                } else {
                    ""
                };
                messages.push(json!({"role":"assistant","content":action}));
                messages.push(json!({"role":"user","content":format!("Tool result{suffix}\n{snippet}\nThe tool already ran. Use answer now if this completes the request.")}));
            }
            if !turn.reply.is_empty() {
                let text = if self.agent {
                    json!({"tool":"answer","input":"","text":turn.reply}).to_string()
                } else {
                    turn.reply.clone()
                };
                messages.push(json!({"role":"assistant","content":text}));
            }
        }
        Ok((messages, schema))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changing_tools_keeps_the_same_history_and_host() {
        let mut t = Thread::default();
        t.turns.push(Turn {
            question: "Keep the current project".into(),
            reply: "OK".into(),
            ..Default::default()
        });
        let (plain, schema) = t.prompt().unwrap();
        assert!(schema.is_none());
        assert!(
            plain[0]["content"]
                .as_str()
                .unwrap()
                .contains(std::env::consts::OS)
        );
        t.agent = true;
        t.rules = Rules::full();
        let (tools, schema) = t.prompt().unwrap();
        assert_eq!(tools[1], plain[1]);
        assert!(!schema.unwrap().to_string().contains("write"));
        t.project = Some("project".into());
        assert!(t.prompt().unwrap().1.unwrap().to_string().contains("write"));
        t.agent = false;
        assert_eq!(t.prompt().unwrap().0, plain);
    }
    #[test]
    fn resumes_without_replaying_actions() {
        let root = tempfile::tempdir().unwrap();
        let mut b = Book::default();
        let mut t = Thread {
            agent: true,
            draft: "keep this".into(),
            ..Default::default()
        };
        t.turns.push(Turn {
            question: "check".into(),
            status: "Needs you".into(),
            ..Default::default()
        });
        b.threads.push(t);
        b.save(root.path()).unwrap();
        let b = Book::open(root.path()).unwrap();
        assert_eq!(b.threads[0].draft, "keep this");
        assert_eq!(b.threads[0].last().status, "Interrupted");
        assert!(!b.threads[0].waiting())
    }
}
