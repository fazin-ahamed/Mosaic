use gpui::{AssetSource, Result, SharedString};
use std::{borrow::Cow, collections::HashMap};

// Lucide paths and Simple Icons marks shared with the design study.
pub struct Assets(HashMap<String, Vec<u8>>);
impl Assets {
    pub fn new() -> Self {
        let data: HashMap<String, String> =
            serde_json::from_str(include_str!("../assets/icons.json")).unwrap();
        Self(data.into_iter().map(|(name,path)|{
            let body=if path.starts_with('<'){format!(r#"<g fill="none" stroke="black" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">{path}</g>"#)}else{format!(r#"<path d="{path}"/>"#)};
            (name,format!(r#"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">{body}</svg>"#).into_bytes())
        }).collect())
    }
}
impl AssetSource for Assets {
    fn load(&self, path: &str) -> Result<Option<Cow<'static, [u8]>>> {
        if let Some(bytes) = self.0.get(path) {
            return Ok(Some(Cow::Owned(bytes.clone())));
        }
        gpui_component_assets::Assets.load(path)
    }
    fn list(&self, path: &str) -> Result<Vec<SharedString>> {
        gpui_component_assets::Assets.list(path)
    }
}
