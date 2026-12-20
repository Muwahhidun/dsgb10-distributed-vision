#!/usr/bin/env python3
"""Materialize a fresh TP4 tree without reading local configuration or switching branches."""
from pathlib import Path
import argparse
import os
import shutil
import subprocess
import tempfile

BASE = "b338f887fa36a5d562d135f04c4b956a63e9d636"
OVERLAY = Path(__file__).resolve().parent / "overlay"


def assemble(upstream, output):
    if output.exists() or output.is_symlink():
        raise SystemExit(f"Refusing to overwrite {output}. Choose a new directory.")
    output = output.resolve()
    if OVERLAY in output.parents:
        raise SystemExit("Choose an output outside overlay/.")
    git = ["git", "--no-replace-objects", "-C", str(upstream)]
    subprocess.run(git + ["cat-file", "-e", BASE + "^{commit}"], check=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "tree"
        stage.mkdir()
        archive = Path(tmp) / "base.tar"
        subprocess.run(git + ["archive", "--format=tar", "-o", str(archive.resolve()), BASE],
                       check=True)
        subprocess.run(["tar", "-xf", str(archive), "-C", str(stage)], check=True)
        for src in sorted(OVERLAY.rglob("*")):
            if src.is_symlink():
                raise SystemExit(f"Unexpected link: {src}")
            if src.is_dir():
                continue
            dst = stage / src.relative_to(OVERLAY)
            if not src.is_file() or dst.resolve() != dst.absolute():
                raise SystemExit(f"Unexpected path: {src}")
            dst.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(src, dst)
        if (stage / "scripts/local.sh").exists():
            raise SystemExit("Unexpected site configuration.")
        output.mkdir()
        for item in stage.iterdir():
            os.rename(item, output / item.name)
    print(f"Prepared {output} from {BASE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path, help="Local clone of Mia's 4x recipe")
    parser.add_argument("output", type=Path, help="New directory in an existing parent")
    args = parser.parse_args()
    assemble(args.upstream.resolve(), args.output.absolute())
