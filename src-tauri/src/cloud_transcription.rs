//! OpenAI-compatible cloud speech-to-text support.
//!
//! The endpoint is intentionally configurable so Handy can use OpenAI,
//! NVIDIA-compatible Parakeet gateways, or a user's own deployment.

use anyhow::{anyhow, Result};
use reqwest::blocking::{multipart, Client};
use serde::Deserialize;
use std::io::Cursor;

pub const CLOUD_MODEL_ID: &str = "cloud-openai-compatible";
const DEFAULT_ENDPOINT: &str = "https://api.openai.com/v1/audio/transcriptions";
const DEFAULT_MODEL: &str = "gpt-4o-mini-transcribe";

#[derive(Debug, Deserialize)]
struct TranscriptionResponse {
    text: String,
}
/// Send 16 kHz mono f32 PCM to an OpenAI-compatible transcription endpoint.
/// Configuration comes from environment variables for this first provider
/// implementation:
///
/// - HANDY_TRANSCRIPTION_API_KEY (required)
/// - HANDY_TRANSCRIPTION_ENDPOINT (optional)
/// - HANDY_TRANSCRIPTION_MODEL (optional)
pub fn transcribe(audio: &[f32], language: Option<&str>) -> Result<String> {
    let api_key = std::env::var("HANDY_TRANSCRIPTION_API_KEY")
        .map_err(|_| anyhow!("HANDY_TRANSCRIPTION_API_KEY is not set"))?;
    if api_key.trim().is_empty() {
        return Err(anyhow!("HANDY_TRANSCRIPTION_API_KEY is empty"));
    }

    let endpoint = std::env::var("HANDY_TRANSCRIPTION_ENDPOINT")
        .unwrap_or_else(|_| DEFAULT_ENDPOINT.to_string());
    let model = std::env::var("HANDY_TRANSCRIPTION_MODEL")
        .unwrap_or_else(|_| DEFAULT_MODEL.to_string());

    let wav = encode_wav(audio)?;
    let mut form = multipart::Form::new()
        .text("model", model)
        .text("response_format", "json")
        .part(
            "file",
            multipart::Part::bytes(wav)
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

    let result: TranscriptionResponse = response.json()?;
    Ok(result.text)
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
        let sample = (sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
        writer.write_sample(sample)?;
    }
    Ok(writer.finalize()?.into_inner())
}
