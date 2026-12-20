//! Test helper: return the actual Rust input to the native tower for one inline file.
use dsfront::vision_preproc::prepare_image;
use std::io::{self, Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut image = Vec::new();
    io::stdin().take((32 << 20) + 1).read_to_end(&mut image)?;
    if image.len() > (32 << 20) {
        return Err("oversized image".into());
    }
    let p = prepare_image(&image)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for x in [p.vit_h, p.vit_w, p.llm_h, p.llm_w, p.rows] {
        out.write_all(&x.to_le_bytes())?;
    }
    for value in p.patches {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}
