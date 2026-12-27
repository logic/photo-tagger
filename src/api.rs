//! The part of OpenAI's Responses API that tenrankai uses: one picture in,
//! keywords and a description out. The prompt is ignored, and the
//! description is always empty: RAM++ gives tags only.

use anyhow::{Context, Result};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
pub struct Request {
    input: Vec<Message>,
}

#[derive(Deserialize)]
struct Message {
    content: Vec<Content>,
}

#[derive(Deserialize)]
#[serde(tag = "type")]
enum Content {
    #[serde(rename = "input_image")]
    Image { image_url: String },
    #[serde(other)]
    Other,
}

impl Request {
    /// The first picture in the request, which must be sent along as a
    /// `data:` address. Pictures are never fetched from elsewhere.
    pub fn picture(&self) -> Result<Vec<u8>> {
        let url = self
            .input
            .iter()
            .flat_map(|message| &message.content)
            .find_map(|content| match content {
                Content::Image { image_url } => Some(image_url),
                Content::Other => None,
            })
            .context("the request has no picture")?;
        let (_, data) = url
            .strip_prefix("data:")
            .and_then(|rest| rest.split_once(";base64,"))
            .context("the picture is not a base64 data: address")?;
        STANDARD
            .decode(data)
            .context("the picture's base64 is broken")
    }
}

pub fn response(tags: &[String]) -> Value {
    let text = json!({ "keywords": tags, "alt_text": "" }).to_string();
    json!({
        "id": "photo-tagger",
        "object": "response",
        "status": "completed",
        "output": [{
            "type": "message",
            "role": "assistant",
            "content": [{ "type": "output_text", "text": text }],
        }],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(image_url: &str) -> Request {
        serde_json::from_value(json!({
            "model": "ram++",
            "input": [{ "role": "user", "content": [
                { "type": "input_text", "text": "Analyze this photograph" },
                { "type": "input_image", "image_url": image_url, "detail": "auto" },
            ]}],
            "max_output_tokens": 300,
        }))
        .unwrap()
    }

    #[test]
    fn finds_the_picture() {
        let picture = request("data:image/jpeg;base64,aGVsbG8=").picture();
        assert_eq!(picture.unwrap(), b"hello");
    }

    #[test]
    fn does_not_fetch_pictures() {
        assert!(request("https://example.com/a.jpg").picture().is_err());
    }

    #[test]
    fn answers_with_the_tags_as_json_text() {
        let answer = response(&["car".into()]);
        let text = answer["output"][0]["content"][0]["text"].as_str().unwrap();
        let text: Value = serde_json::from_str(text).unwrap();
        assert_eq!(text, json!({ "keywords": ["car"], "alt_text": "" }));
    }
}
