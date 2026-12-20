"""Compare the actual native preprocessor to Mia on deterministic, non-private images.

Optional GPU check runs the same BF16 patch input through both towers. This is
separate from the end-to-end comparison, since JPEG decoders can disagree.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from PIL import Image, ImageDraw
import torch


def cases():
    for name, rgb in (("red", "red"), ("blue", "blue")):
        yield name, Image.new("RGB", (319, 217), rgb), "PNG", {}
    for name, w, h in [("odd", 127, 283), ("wide", 1801, 479), ("document", 1382, 962)]:
        image = Image.new("RGB", (w, h), "#feffff")
        draw = ImageDraw.Draw(image)
        for i in range(0, w, 53):
            draw.line((i, 0, w - i, h - 1), fill=(i % 256, 91, 157), width=3)
        for j in range(7, h, 37):
            draw.rectangle((w//8, j, w//3, j + 4), fill="#102030")
        yield name, image, "PNG", {}
    exif = Image.Exif()
    exif[274] = 6
    yield "exif-png", image, "PNG", {"exif": exif}
    yield "exif-jpeg", image, "JPEG", {"exif": exif, "quality": 95}
    yield "lossless-webp", image, "WEBP", {"lossless": True}


def prepare(ve, helper, raw):
    normalized = ve._normalize_exif(raw)
    patches, h, w, lh, lw = ve.ip.load_image({"data": normalized}, ve.args)
    types = ve.ip.image_token_types(lh, lw)
    data = subprocess.run([helper], input=raw, stdout=subprocess.PIPE,
                          check=True, timeout=60).stdout
    grid = h, w, lh, lw
    if struct.unpack_from("<5I", data) != (*grid, types.numel()):
        raise ValueError(f"grid mismatch, expected {grid} and {types.numel()} rows")
    if len(data) != 20 + patches.numel() * 2:
        raise ValueError("invalid native patch length")
    native = torch.frombuffer(bytearray(data[20:]), dtype=torch.bfloat16).reshape_as(patches)
    return patches, native, types, grid


def compare_rows(output, reference, types, image_id):
    if len(output) != reference.numel() * reference.element_size():
        raise ValueError("invalid native embedding length")
    got = torch.frombuffer(bytearray(output), dtype=torch.bfloat16).reshape_as(reference)
    a, b = got.float(), reference.float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite rows")
    image = types.cpu() == image_id
    if not torch.equal(got[~image], reference[~image]):
        raise ValueError("delimiter rows changed")
    x, y = a[image], b[image]
    error = (x - y).abs()
    return dict(max_abs=error.max().item(),
                relative_l2=(error.norm() / y.norm().clamp_min(1e-12)).item(),
                min_cosine=torch.nn.functional.cosine_similarity(x, y).min().item(),
                outside_tolerance=int((error > 0.05 + 0.02 * y.abs()).sum()))


def gpu_check(ve, opts, patches, native, types, grid, tmp):
    file = tmp / "patches.bin"
    out = tmp / "rows.bin"
    native.view(torch.int16).numpy().tofile(file)
    subprocess.run([opts.encoder, "encode", opts.manifest, file, str(grid[0]), str(grid[1]),
                    out, "--iters", "1"], check=True, timeout=180, stdout=sys.stderr)
    raw = out.read_bytes()
    result = {}
    for key, source in [("same_input", native), ("end_to_end", patches)]:
        if key == "end_to_end" and torch.equal(patches, native):
            result[key] = result["same_input"]
            continue
        with redirect_stdout(sys.stderr):
            rows, _ = ve.encode(source, types, grid)
        result[key] = compare_rows(raw, rows.cpu(), types, ve.ip.IMAGE)
        del rows
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[2] / "ref")
    parser.add_argument("--encoder", type=Path)
    parser.add_argument("--manifest", type=Path)
    opts = parser.parse_args()
    if bool(opts.encoder) != bool(opts.manifest):
        parser.error("--encoder and --manifest must be supplied together")
    if opts.encoder and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    saved = sys.argv
    try:
        sys.argv = [saved[0], "--model", str(opts.model)]
        import vision_encoder as ve
    finally:
        sys.argv = saved
    torch.set_num_threads(2)
    ok = True
    with tempfile.TemporaryDirectory() as d:
        for name, im, fmt, kwargs in cases():
            stream = io.BytesIO()
            im.save(stream, format=fmt, **kwargs)
            # ve.load() sets a process-wide CUDA default device. Keep subsequent
            # CPU preprocessing and row comparisons on the host.
            with torch.device("cpu"):
                p, n, types, grid = prepare(ve, opts.helper, stream.getvalue())
            diff = (p.float() - n.float()).abs()
            result = dict(case=name, grid=grid, rows=types.numel(),
                          changed=int(torch.count_nonzero(diff)), values=diff.numel(),
                          max_abs=diff.max().item(), mean_abs=diff.mean().item())
            if result["changed"]:
                ok = False
            if opts.encoder:
                result["gpu"] = gpu_check(ve, opts, p, n, types, grid, Path(d))
                if any(m["outside_tolerance"] for m in result["gpu"].values()):
                    ok = False
            print(json.dumps(result, allow_nan=False), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
