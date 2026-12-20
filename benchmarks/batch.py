#!/usr/bin/env python3
"""Replay the 43-image and long-text schedule on an isolated loopback endpoint."""
import argparse
import base64
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import http.client
from io import BytesIO
from itertools import permutations
import json
from pathlib import Path
import random
import time

from PIL import Image, ImageDraw


WORDS = "cat table sky one right sun apple land tree work time room wall west green rain stone river water light".split()
OFFSETS = (.12, 3., -7.)
SCHEDULE = [x for part in list(permutations(OFFSETS)) * 3 + [OFFSETS, OFFSETS[::-1]] for x in part]


def panel(index):
    image = Image.new("RGB", (1280, 720), (230, 238, 250))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1280, 60), fill=(24, 40, 72))
    draw.text((20, 20), f"Test panel {index}", fill="white")
    size = 1280 * 54 * 3
    noise = random.Random(index).getrandbits(8 * size).to_bytes(size, "little")
    image.paste(Image.frombytes("RGB", (1280, 54), noise), (0, 666))
    buf = BytesIO()
    image.save(buf, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return {"type": "image_url", "image_url": {"url": uri}}


def payload(model, content):
    return json.dumps(dict(model=model, messages=[dict(role="user", content=content)],
                           temperature=0, reasoning_effort="none", stream=True,
                           stream_options={"include_usage": True}, max_tokens=12)).encode()


def inputs(model, i):
    words = random.Random(234 + i).choices(WORDS, k=209503 - 141 + 128)
    text = chr(65 + i % 26) + " " + " ".join(words) + "\nReply with just the word OK."
    images = [{"type": "text", "text": "Check the panels."}]
    images.extend(panel(j + 100 * i) for j in range(43))
    images.append({"type": "text", "text": "Reply with just the word OK."})
    return payload(model, text), payload(model, images)


def ask(port, body, expected):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=150)
    try:
        start = time.monotonic()
        conn.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"HTTP {response.status}")
        first, usage, text = None, {}, ""
        for line in response:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip() == b"[DONE]":
                break
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError("Server returned an error event")
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                part = choice.get("delta", {}).get("content")
                if part:
                    first = first or time.monotonic()
                    text += part
        else:
            raise RuntimeError("Missing SSE terminator")
        end = time.monotonic()
        if text.strip() != "OK" or not first:
            raise RuntimeError("Unexpected output")
        if usage["prompt_tokens"] != expected or usage["prompt_tokens_details"]["cached_tokens"] != 0:
            raise RuntimeError("Input length or cache state differs from the reference run")
        return start, first, end
    finally:
        conn.close()


def run(args):
    with open(args.out, "x", newline="") as f, ThreadPoolExecutor(2) as pool:
        out = csv.writer(f)
        out.writerow(["pair", "offset_s", "image_ttft_s", "wall_s", "overlapped"])
        for i, offset in enumerate(SCHEDULE[:args.pairs]):
            if Path("STOP").exists():
                raise SystemExit("Stopped before next pair")
            text, image = inputs(args.model, i)
            print(i, sha256(text).hexdigest(), sha256(image).hexdigest(), flush=True)
            calls = [("text", text, 209503), ("image", image, 24912)]
            if offset < 0:
                calls.reverse()
            jobs = {}
            for name, body, count in calls:
                if jobs:
                    time.sleep(abs(offset))
                jobs[name] = pool.submit(ask, args.port, body, count)
            t, v = jobs["text"].result(), jobs["image"].result()
            overlap = max(t[0], v[0]) < min(t[2], v[2])
            wall = max(t[2], v[2]) - min(t[0], v[0])
            out.writerow([i + 1, offset, round(v[1] - v[0], 6), round(wall, 4), int(overlap)])
            f.flush()
            time.sleep(.85)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash-1214")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--pairs", type=int, choices=(3, 60), default=3)
    parser.add_argument("--out", default="batch-run.csv")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a valid isolated loopback port")
    run(args)
