//! Native transport v1. Keep Mia's span table & prefix planning; only the trailing data changes.
use crate::{
    vision::{self, Encoded},
    vision_preproc,
};
#[cfg(test)]
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    sync::{Arc, OnceLock},
    time::Instant,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub(crate) const PAGED: &str = "native-paged";
pub(crate) const PAGE_FLAG: u32 = 1 << 30;
pub(crate) fn is_native(addr: &str) -> bool {
    matches!(addr, ADDRESS | PAGED)
}
pub(crate) fn count(tag: u32) -> Result<usize, String> {
    if tag & PATCH_FLAG != 0 && tag & PAGE_FLAG != 0 {
        return Err("mixed image formats".into());
    }
    Ok((tag & !(PATCH_FLAG | PAGE_FLAG)) as usize)
}

pub(crate) const ADDRESS: &str = "native";
pub(crate) const PATCH_FLAG: u32 = 1 << 31;
const MAX_PATCHES: u64 = 16384;
const PATCH_BYTES: usize = 3 * 14 * 14 * 2;

pub(crate) fn patch_bytes(h: u32, w: u32, rows: u32) -> Result<usize, String> {
    let count = u64::from(h) * u64::from(w);
    if !(1..=MAX_PATCHES).contains(&count)
        || rows > vision::MAX_IMAGE_ROWS as u32
        || h.div_ceil(3) * (w.div_ceil(3) + 1) + 2 != rows
    {
        return Err("cannot read image: invalid native grid".into());
    }
    Ok(count as usize * PATCH_BYTES)
}

// Adapted from Jason RC2 vision_paged.rs. The frontend owns compressed sources until DONE
// (including a resumed read). A cancelled worker can hold at most one source past cancellation.
static SOURCES: OnceLock<Arc<Semaphore>> = OnceLock::new();
const SOURCE_BYTES: usize = 512 << 20;
pub(crate) struct Source {
    bytes: Vec<u8>,
    _permit: Option<OwnedSemaphorePermit>,
    h: u32,
    w: u32,
    rows: u32,
}
impl Source {
    pub(crate) fn patches(&self) -> Result<Vec<u16>, String> {
        let p = vision_preproc::prepare_image(&self.bytes)?;
        if (p.vit_h, p.vit_w, p.rows, p.patches.len() * 2)
            != (
                self.h,
                self.w,
                self.rows,
                patch_bytes(self.h, self.w, self.rows)?,
            )
        {
            return Err("cannot read image: native descriptor mismatch".into());
        }
        Ok(p.patches)
    }
}
pub(crate) type Pages = Vec<Arc<Source>>;

pub(crate) async fn prepare_mode(
    records: &[Value],
    max_rows: usize,
    paged: bool,
) -> Result<(Encoded, Option<Pages>), String> {
    let start = Instant::now();
    if records.is_empty() || records.len() > vision::MAX_IMAGES {
        return Err(format!("at most {} images per request", vision::MAX_IMAGES));
    }
    let mut data = vec![0; vision::span_table_len(records.len())];
    let mut rows = Vec::with_capacity(records.len());
    let mut hashes = Vec::with_capacity(records.len());
    let mut total = 0usize;
    let mut pages = paged.then(Vec::new);
    let mut unique = HashMap::new();
    for record in records {
        let bytes = crate::media::Kind::Image
            .load(record)
            .await
            .map_err(|e| format!("cannot read image: {e}"))?;
        let (bytes, digest, h, w, n) = tokio::task::spawn_blocking(move || -> Result<_, String> {
            let (h, w, n) = vision_preproc::image_grid(&bytes)?;
            patch_bytes(h, w, n)?;
            let digest: [u8; 32] = Sha256::new()
                .chain_update(b"dsv-1214-rc2-native-v1\0")
                .chain_update(&bytes)
                .finalize()
                .into();
            Ok((bytes, digest, h, w, n))
        })
        .await
        .map_err(|_| "native image inspection failed")??;
        total += n as usize;
        if total > max_rows {
            return Err(vision::too_many_rows(max_rows, total));
        }
        rows.push(n);
        hashes.push(u64::from_le_bytes(digest[..8].try_into().unwrap()));
        data.extend_from_slice(&h.to_le_bytes());
        data.extend_from_slice(&w.to_le_bytes());
        let mut source = Source {
            bytes,
            h,
            w,
            rows: n,
            _permit: None,
        };
        if let Some(ref mut images) = pages {
            data.extend_from_slice(&digest);
            if let std::collections::hash_map::Entry::Vacant(slot) = unique.entry(digest) {
                let budget = SOURCES.get_or_init(|| Arc::new(Semaphore::new(SOURCE_BYTES)));
                source._permit = Some(
                    budget
                        .clone()
                        .try_acquire_many_owned(
                            source.bytes.capacity().try_into().unwrap_or(u32::MAX),
                        )
                        .map_err(|_| "native vision source store is busy")?,
                );
                slot.insert(Arc::new(source));
            }
            images.push(Arc::clone(&unique[&digest]));
        } else {
            let patches = tokio::task::spawn_blocking(move || source.patches())
                .await
                .map_err(|_| "native image preparation failed")??;
            data.try_reserve(patches.len() * 2)
                .map_err(|_| "native image allocation failed")?;
            for v in patches {
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    Ok((
        Encoded {
            rows,
            hashes,
            data,
            ms: start.elapsed().as_secs_f64() * 1e3,
        },
        pages,
    ))
}

pub(crate) fn payload(starts: &[u32], e: Encoded, paged: bool) -> Vec<u8> {
    let mut data = vision::payload(starts, e);
    let flag = if paged { PAGE_FLAG } else { PATCH_FLAG };
    data[..4].copy_from_slice(&(flag | starts.len() as u32).to_le_bytes());
    data
}

#[cfg(test)]
async fn prepare(records: &[Value], max_rows: usize) -> Result<Encoded, String> {
    prepare_mode(records, max_rows, false).await.map(|p| p.0)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use image::ImageEncoder;
    use serde_json::json;
    fn png(rgb: [u8; 3]) -> String {
        let mut bytes = vec![];
        image::codecs::png::PngEncoder::new(&mut bytes)
            .write_image(&rgb, 1, 1, image::ExtendedColorType::Rgb8)
            .unwrap();
        STANDARD.encode(bytes)
    }
    #[tokio::test]
    async fn identity_and_limits() {
        let red = png([255, 0, 0]);
        let blue = png([0, 0, 255]);
        let records = [
            json!({"url":format!("data:image/png;base64,{red}")}),
            json!({"source":{"data":red}}),
            json!({"data":blue}),
        ];
        let e = prepare(&records, 3300).await.unwrap();
        assert_eq!(e.hashes[0], e.hashes[1]);
        assert_ne!(e.hashes[0], e.hashes[2]);
        assert_eq!(e.rows, vec![e.rows[0]; 3]);
        assert!(prepare(&records, e.rows[0] as usize)
            .await
            .err()
            .unwrap()
            .starts_with("at most "));
        let n = e.rows[0];
        let b = payload(&[0, n, 2 * n], e, false);
        assert_eq!(
            u32::from_le_bytes(b[..4].try_into().unwrap()),
            PATCH_FLAG | 3
        );
        assert!(prepare(&[json!({"url":"http://127.0.0.1/a.png"})], 55000)
            .await
            .is_err());
        assert!(prepare(&[json!({"data":"!"})], 55000).await.is_err());
        validate_packet(&b);
    }

    #[tokio::test]
    async fn batch_of_43_pngs() {
        let records = (0..43)
            .map(|i| json!({"data":png([i,0,255-i])}))
            .collect::<Vec<_>>();
        let e = prepare(&records, 55000).await.unwrap();
        assert_eq!(
            e.hashes
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            43
        );
        let mut start = 0;
        let starts = e
            .rows
            .iter()
            .map(|n| {
                let at = start;
                start += n;
                at
            })
            .collect::<Vec<u32>>();
        let (desc, sources) = prepare_mode(&records, 55000, true).await.unwrap();
        let sources = sources.unwrap();
        assert_eq!(desc.rows, e.rows);
        assert_eq!(desc.hashes, e.hashes);
        let small = payload(&starts, desc, true);
        assert_eq!(small.len(), 2412);
        validate_packet(&small);
        let mut offset = vision::span_table_len(43);
        for source in &sources {
            offset += 8;
            for x in source.patches().unwrap() {
                assert_eq!(e.data[offset..offset + 2], x.to_le_bytes());
                offset += 2;
            }
        }
        assert_eq!(offset, e.data.len());
        let packet = payload(&starts, e, false);
        assert!(packet.len() < crate::protocol::MAX_FRAME);
        validate_packet(&packet);
    }

    pub(crate) fn validate_packet(b: &[u8]) {
        if let Some(parser) = std::env::var_os("VISION_PACKET_TEST") {
            use std::{
                io::Write,
                process::{Command, Stdio},
            };
            let mut child = Command::new(parser)
                .arg("--stdin")
                .stdin(Stdio::piped())
                .spawn()
                .unwrap();
            child.stdin.take().unwrap().write_all(b).unwrap();
            assert!(child.wait().unwrap().success());
        }
    }
}
