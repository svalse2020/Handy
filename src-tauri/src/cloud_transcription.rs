//! Cloud speech-to-text provider adapters.

use crate::settings::{
    AppSettings, CLOUD_PROVIDER_GOOGLE, CLOUD_PROVIDER_NVIDIA, CLOUD_PROVIDER_OPENAI,
};
use anyhow::{anyhow, Result};
use base64::Engine;
use reqwest::blocking::{multipart, Client};
use serde::{Deserialize, Serialize};
use std::io::Cursor;

pub const CLOUD_MODEL_ID: &str = "cloud-openai-compatible";
const DEFAULT_OPENAI_ENDPOINT: &str = "https://api.openai.com/v1/audio/transcriptions";
const DEFAULT_OPENAI_MODEL: &str = "gpt-4o-mini-transcribe";
const DEFAULT_GOOGLE_MODEL: &str = "gemini-2.5-flash";

#[derive(Debug, Deserialize)]
struct TranscriptionResponse {
    text: String,
}

#[derive(Debug, Serialize)]
struct GoogleRequest {
    contents: [GoogleContent; 1],
}

#[derive(Debug, Serialize)]
struct GoogleContent {
    parts: [GooglePart; 2],
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
enum GooglePart {
    Text(String),
    InlineData { mime_type: String, data: String },
}

#[derive(Debug, Deserialize)]
struct GoogleResponse {
    candidates: Vec<GoogleCandidate>,
}

#[derive(Debug, Deserialize)]
struct GoogleCandidate {
    content: GoogleResponseContent,
}

#[derive(Debug, Deserialize)]
struct GoogleResponseContent {
    parts: Vec<GoogleResponsePart>,
}

#[derive(Debug, Deserialize)]
struct GoogleResponsePart {
    text: Option<String>,
}

/// Transcribe through the selected provider.
///
/// Configuration:
/// - HANDY_TRANSCRIPTION_PROVIDER: openai, google, or nvidia
/// - HANDY_TRANSCRIPTION_API_KEY: required provider key
/// - HANDY_TRANSCRIPTION_ENDPOINT: optional for OpenAI/NVIDIA
/// - HANDY_TRANSCRIPTION_MODEL: optional model override
pub fn transcribe(audio: &[f32], language: Option<&str>, settings: &AppSettings) -> Result<String> {
    let configured_provider = std::env::var("HANDY_TRANSCRIPTION_PROVIDER")
        .unwrap_or_else(|_| settings.cloud_transcription_provider.clone())
        .to_lowercase();
    let provider = match configured_provider.as_str() {
        "gemini" => CLOUD_PROVIDER_GOOGLE,
        "openai-compatible" => CLOUD_PROVIDER_OPENAI,
        other => other,
    };
    let api_key = std::env::var("HANDY_TRANSCRIPTION_API_KEY")
        .ok()
        .or_else(|| settings.cloud_transcription_api_keys.get(provider).cloned())
        .ok_or_else(|| anyhow!("No API key configured for cloud provider '{}'", provider))?;
    if api_key.trim().is_empty() {
        return Err(anyhow!(
            "API key for cloud provider '{}' is empty",
            provider
        ));
    }
    let wav = encode_wav(audio)?;

    match provider.as_str() {
        CLOUD_PROVIDER_GOOGLE => transcribe_google(&api_key, &wav, language, settings),
        CLOUD_PROVIDER_NVIDIA => transcribe_openai_compatible(
            &api_key,
            &wav,
            language,
            &provider,
            "parakeet-tdt-0.6b-v2",
            None,
            settings,
        ),
        CLOUD_PROVIDER_OPENAI => transcribe_openai_compatible(
            &api_key,
            &wav,
            language,
            &provider,
            DEFAULT_OPENAI_MODEL,
            Some(DEFAULT_OPENAI_ENDPOINT),
            settings,
        ),
        other => Err(anyhow!(
            "Unknown cloud transcription provider '{}'; use openai, google, or nvidia",
            other
        )),
    }
}

fn transcribe_openai_compatible(
    api_key: &str,
    wav: &[u8],
    language: Option<&str>,
    provider: &str,
    default_model: &str,
    default_endpoint: Option<&str>,
    settings: &AppSettings,
) -> Result<String> {
    let endpoint = std::env::var("HANDY_TRANSCRIPTION_ENDPOINT")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            settings
                .cloud_transcription_endpoints
                .get(provider)
                .cloned()
        })
        .filter(|value| !value.trim().is_empty())
        .or_else(|| default_endpoint.map(str::to_string))
        .ok_or_else(|| anyhow!("A transcription endpoint is required for NVIDIA"))?;
    let model = std::env::var("HANDY_TRANSCRIPTION_MODEL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| settings.cloud_transcription_models.get(provider).cloned())
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| default_model.to_string());
    let mut form = multipart::Form::new()
        .text("model", model)
        .text("response_format", "json")
        .part(
            "file",
            multipart::Part::bytes(wav.to_vec())
                .file_name("handy-recording.wav")
                .mime_str("audio/wav")?,
        );
    if let Some(language) = language.filter(|value| !value.is_empty() && *value != "auto") {
        form = form.text("language", language.to_string());
    }
    let response = Client::builder()
        .build()?
        .post(endpoint)
        .bearer_auth(api_key)
        .multipart(form)
        .send()?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().unwrap_or_default();
        return Err(anyhow!("Cloud transcription failed ({}): {}", status, body));
    }
    Ok(response.json::<TranscriptionResponse>()?.text)
}

fn transcribe_google(
    api_key: &str,
    wav: &[u8],
    language: Option<&str>,
    settings: &AppSettings,
) -> Result<String> {
    let model = std::env::var("HANDY_TRANSCRIPTION_MODEL")
        .ok()
        .filter(|value| !value.trim().is_empty())
        .or_else(|| {
            settings
                .cloud_transcription_models
                .get(CLOUD_PROVIDER_GOOGLE)
                .cloned()
        })
        .filter(|value| !value.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_GOOGLE_MODEL.to_string());
    let endpoint = format!(
        "https://generativelanguage.googleapis.com/v1beta/models/{}:generateContent",
        model
    );
    let language_hint = language
        .filter(|value| !value.is_empty() && *value != "auto")
        .map(|value| format!(" in {}", value))
        .unwrap_or_default();
    let body = GoogleRequest {
        contents: [GoogleContent {
            parts: [
                GooglePart::Text(format!(
                    "Transcribe this audio exactly as spoken{}. Return only the transcript text, with punctuation and capitalization.",
                    language_hint
                )),
                GooglePart::InlineData {
                    mime_type: "audio/wav".to_string(),
                    data: base64::engine::general_purpose::STANDARD.encode(wav),
                },
            ],
        }],
    };
    let response = Client::builder()
        .build()?
        .post(endpoint)
        .header("x-goog-api-key", api_key)
        .json(&body)
        .send()?;
    let status = response.status();
    if !status.is_success() {
        let body = response.text().unwrap_or_default();
        return Err(anyhow!(
            "Google transcription failed ({}): {}",
            status,
            body
        ));
    }
    response
        .json::<GoogleResponse>()?
        .candidates
        .into_iter()
        .flat_map(|candidate| candidate.content.parts)
        .find_map(|part| part.text)
        .filter(|text| !text.trim().is_empty())
        .ok_or_else(|| anyhow!("Google transcription returned no text"))
}

fn encode_wav(audio: &[f32]) -> Result<Vec<u8>> {
    let cursor = Cursor::new(Vec::new());
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 16_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::new(cursor, spec)?;
    for &sample in audio {
        writer.write_sample((sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)?;
    }
    Ok(writer.finalize()?.into_inner())
}
