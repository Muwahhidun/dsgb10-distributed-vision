//! Short-lived, CPU-only PyAV worker. Frames return through Mia's standard video expansion.
use crate::media::Kind;
use serde_json::{json, Value};
use std::{process::Stdio, time::Duration};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::Command,
    sync::Semaphore,
    time::timeout,
};

#[derive(Debug, Clone)]
pub struct Decoder {
    pub python: String,
    pub script: String,
}

const FRAME_BYTES: usize = 64 << 20;
const UNAVAILABLE: &str = "video decoder unavailable";
static DECODER: Semaphore = Semaphore::const_new(1);

impl Decoder {
    async fn clip(
        &self,
        bytes: Vec<u8>,
        count: usize,
        remaining: usize,
    ) -> Result<(Value, usize), String> {
        let mut child = Command::new(&self.python)
            .args([
                "-I",
                "-B",
                &self.script,
                "-",
                "--max-frames",
                &count.to_string(),
            ])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| UNAVAILABLE)?;
        let mut input = child.stdin.take().ok_or(UNAVAILABLE)?;
        let output = child.stdout.take().ok_or(UNAVAILABLE)?;
        let mut raw = Vec::new();
        // Drain stdout concurrently so early decoder errors cannot deadlock a large upload.
        let write = async move { input.write_all(&bytes).await };
        let cap = remaining + 1;
        let mut reader = output.take(cap as u64);
        let (sent, read) = tokio::join!(write, reader.read_to_end(&mut raw));
        read.map_err(|_| UNAVAILABLE)?;
        if raw.len() == cap {
            return Err("cannot read the video: decoded frames too large".into());
        }
        let status = child.wait().await.map_err(|_| UNAVAILABLE)?;
        let result: Value = serde_json::from_slice(&raw).map_err(|_| UNAVAILABLE)?;
        if !status.success() || result["ok"] != true || sent.is_err() {
            return Err("cannot read the video: not a readable clip".into());
        }
        if result["frames"]
            .as_array()
            .is_none_or(|v| v.is_empty() || v.len() > count)
        {
            return Err("video decoder returned invalid frame count".into());
        }
        Ok((result, raw.len()))
    }

    pub(crate) async fn decode(&self, videos: &[Value], budget: usize) -> Result<Value, String> {
        let _slot = DECODER.try_acquire().map_err(|_| "video decoder busy")?;
        let mut clips = Vec::with_capacity(videos.len());
        let mut remaining = FRAME_BYTES;
        for v in videos {
            let count =
                (v["max_frames"].as_u64().unwrap_or(32) as usize).min(budget / videos.len());
            let bytes = Kind::Video
                .load(v)
                .await
                .map_err(|e| format!("cannot read the video: {e}"))?;
            let (clip, size) = timeout(Duration::from_secs(60), self.clip(bytes, count, remaining))
                .await
                .map_err(|_| "video decoding timed out")??;
            remaining -= size;
            clips.push(clip);
        }
        let mut reply = json!({"ok":true});
        reply["videos"] = Value::Array(clips);
        Ok(reply)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{native_vision, server, video};
    use base64::{engine::general_purpose::STANDARD, Engine};

    fn decoder() -> Decoder {
        Decoder {
            python: std::env::var("VISION_PYTHON").unwrap_or_else(|_| "python3".into()),
            script: format!(
                "{}/../tools/vision/video_frames.py",
                env!("CARGO_MANIFEST_DIR")
            ),
        }
    }

    async fn materialize(req: &mut Value, addr: &str, cap: usize) -> Vec<u64> {
        let mut cfg = server::tests::cfg();
        cfg.vision_addr = Some(addr.to_owned());
        cfg.max_images = cap;
        video::expand(req, Some(addr), cap, Some(&decoder()))
            .await
            .unwrap();
        let p = server::prepare(&cfg, req).unwrap();
        let (enc, pages) =
            native_vision::prepare_mode(&p.images, 55000, addr == native_vision::PAGED)
                .await
                .unwrap();
        if let Some(pages) = pages {
            for page in pages {
                assert!(!page.patches().unwrap().is_empty());
            }
        }
        let hashes = enc.hashes.clone();
        let mut start = 0;
        let starts: Vec<_> = enc
            .rows
            .iter()
            .map(|n| {
                let at = start;
                start += *n;
                at
            })
            .collect();
        let packet = native_vision::payload(&starts, enc, addr == native_vision::PAGED);
        native_vision::tests::validate_packet(&packet);
        hashes
    }

    #[tokio::test]
    #[ignore = "requires VISION_PYTHON with PyAV and Pillow"]
    async fn mp4_to_native_pages() {
        let raw = std::process::Command::new(&decoder().python)
            .args([
                "-B",
                "-c",
                "from test_video_frames import clip; import sys; sys.stdout.buffer.write(clip())",
            ])
            .current_dir("../tools/vision")
            .output()
            .unwrap();
        assert!(raw.status.success());
        let video = json!({"type":"video_url","video_url":{"url":format!("data:video/mp4;base64,{}",STANDARD.encode(raw.stdout)),"max_frames":3}});
        let request = json!({"messages":[{"role":"user","content":[video,{"type":"text","text":"read frames"}]}]});
        let mut expanded = request.clone();
        let hashes = materialize(&mut expanded, native_vision::PAGED, 3).await;
        assert_eq!(hashes.len(), 3);
        assert_ne!(hashes[0], hashes[2]);
        let parts = &expanded["messages"][0]["content"];
        assert_eq!(parts[1]["text"], "[Video 1, frame 1 at 0.000 seconds]");
        assert_eq!(parts[5]["text"], "[Video 1, frame 3 at 2.000 seconds]");
        assert_eq!(
            materialize(&mut request.clone(), native_vision::ADDRESS, 3).await,
            hashes
        );
        let mut mixed = json!({"messages":[{"role":"user","content":[parts[4],video,video]}]});
        let mut too_many = mixed.clone();
        assert!(video::expand(
            &mut too_many,
            Some(native_vision::PAGED),
            2,
            Some(&decoder())
        )
        .await
        .unwrap_err()
        .contains("at most 2"));
        assert_eq!(
            materialize(&mut mixed, native_vision::PAGED, 5).await,
            vec![hashes[1], hashes[0], hashes[2], hashes[0], hashes[2]]
        );
        assert!(decoder()
            .decode(&[json!({"data":"QUJD"})], 3)
            .await
            .unwrap_err()
            .starts_with("cannot read the video"));
    }

    #[tokio::test]
    #[ignore = "requires public test URLs and VISION_PYTHON with PyAV and Pillow"]
    async fn remote_inputs() {
        let image = std::env::var("TEST_IMAGE_URL").unwrap();
        let video = std::env::var("TEST_VIDEO_URL").unwrap();
        let mut request = json!({"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":image}},
            {"type":"video_url","video_url":{"url":video,"max_frames":3}},
            {"type":"text","text":"read inputs"}]}]});
        let hashes = materialize(&mut request, native_vision::PAGED, 4).await;
        assert_eq!(hashes.len(), 4);
        assert_ne!(hashes[1], hashes[3]);
        assert_eq!(
            materialize(&mut request, native_vision::ADDRESS, 4).await,
            hashes
        );
    }
}
