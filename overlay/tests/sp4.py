#!/usr/bin/env python3
"""Client-only smoke and timing probes for a loopback native vision service.

    python3 tests/sp4.py --base http://127.0.0.1:18889/v1 --iters 11 --mixed

    python3 tests/sp4.py --base http://127.0.0.1:18889/v1 --iters 7 --seed 51891 --pairs

Run --pairs in a fresh directory. It creates mix.jsonl, starting with a
warmup at i=0, then performs cancellation, arrival and OCR checks.
These checks require Pillow and the DejaVu Sans Bold font.

Adapted from Jason RC3 tools/vision/sp4_test.py (ds41f-4xgx10-switchless/engine/vision/LICENSE.jason).
Use a fresh session store per mode. The seed reproduces the Dec 19 synthetic
workload. An identical rerun on a warm engine is not a cold benchmark.

Run on an idle, isolated lab endpoint in each mode. The client cannot tell which
encoder ran: check rank logs for the actual path and cancellation. First text is
measured after building the request, not at the first HTTP header or SSE event.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import http.client
import json
import hashlib
import random
import statistics
import struct
import threading
import time
from urllib.parse import urlsplit
import zlib


def check(ok, why):
    if not ok:
        raise RuntimeError(why)


def panel(rng, color, width=1568, height=980):
    # 70 x 112 patches -> 24 x 38 aligned positions + 24 newlines + two delimiters.
    # Vary real pixels, not just PNG metadata, to miss both source and pixel caches.
    def chunk(tag, payload):
        return struct.pack('>I', len(payload)) + tag + payload + struct.pack('>I', zlib.crc32(tag + payload))

    rgb = {'red': b'\xff\x00\x00', 'blue': b'\x00\x00\xff'}[color]
    row = b'\x00' + rgb * width
    raw = b'\x00' + rng.getrandbits(768).to_bytes(96, "little") + row[97:] + row * (height - 1)
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header) + chunk(b'IDAT', zlib.compress(raw, 1))
           + chunk(b'IEND', b''))
    return dict(type='image', source=dict(type='base64', media_type='image/png',
                                          data=base64.b64encode(png).decode('ascii')))


COUNT = 'List the integers from 1 to 2000, separated by commas. No abbreviation or commentary.'


def visible_gaps(ticks, start, end):
    gaps = [1000 * (b - a) for a, b in zip(ticks, ticks[1:]) if a <= end and b >= start]
    check(gaps and ticks[0] <= start and ticks[-1] > end, 'text did not span the image request')
    return gaps


def digit_panel(font, top, bottom):
    import io
    from PIL import Image, ImageDraw
    im = Image.new('RGB', (1568, 980), 'white')
    draw = ImageDraw.Draw(im)
    for y, value in [(160, top), (820, bottom)]:
        draw.text((784, y), value, fill='black', font=font, anchor='mm')
    buf = io.BytesIO()
    im.save(buf, 'PNG')
    return dict(type='image', source=dict(type='base64', media_type='image/png',
                                         data=base64.b64encode(buf.getvalue()).decode()))


def wait_idle(get):
    for _ in range(100):
        stats = {line.split()[0]: float(line.split()[1]) for line in get('/metrics').decode().splitlines()
                 if line.startswith('tensorfold:') and len(line.split()) == 2}
        if stats['tensorfold:requests_running'] == stats['tensorfold:requests_waiting'] == 0:
            return stats['tensorfold:time_to_first_token_seconds_count']
        time.sleep(.05)
    raise RuntimeError('busy after pair')


def pairs(args, rng, get, stream, picture):
    from PIL import ImageFont
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 140)

    def start_text(label, prefix, limit):
        ready = threading.Event()
        ongoing = pool.submit(stream, label, prefix + COUNT, limit=limit, ready=ready)
        check(ready.wait(15), 'no active text stream')
        return ongoing

    from pathlib import Path
    def guard():
        check(not Path('STOP').exists(), 'stopped by operator')

    with open('mix.jsonl', 'x') as out, ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(args.iters + 1):
            guard()
            color = ('red', 'blue')[i % 2]
            image = panel(rng, color)
            before = wait_idle(get)
            t0 = time.monotonic()
            ongoing = start_text(f'text-{i}', f'Run {i}. ', 768)
            delay = (0,450,1800)[(i-1)%3] if i else 0
            if delay: time.sleep(delay / 1000)
            start = time.monotonic()
            first, n, hit, _ = picture(f'img-{i}', image, color)
            end = time.monotonic()
            tf, tn, th, ticks = ongoing.result()
            elapsed = (time.monotonic() - t0) * 1000
            gaps = visible_gaps(ticks, start, end)
            check(hit == th == 0 and n >= 938, 'pair must be cold')
            check(wait_idle(get) - before == 2, 'unexpected traffic')
            record = dict(i=i,delay_ms=delay,actual_delay_ms=(start-ticks[7])*1000, first_text_ms=first, image_elapsed_ms=1000 * (end - start),
                          prompt=n, cached=hit, text_first_ms=tf, text_prompt=tn, text_cached=th,
                          gap_ms=max(gaps), deltas=len(gaps), wall_ms=elapsed,
                          gaps_over_60ms=[round(x, 3) for x in gaps if x >= 60])
            print(json.dumps(record), file=out, flush=True)
            print('pair', i, round(max(gaps), 1), round(first, 1), round(elapsed, 1))
            time.sleep(.12)

        for j,limit in enumerate([48,64,96,128,160,192,64,96,128]):
            guard()
            before = wait_idle(get)
            color = ('red','blue')[j%2]
            image = panel(rng,color)
            ongoing = start_text('finish-'+str(j),f'Finish {j}. ',limit)
            t0=time.monotonic()
            first,n,hit,arr=picture('endimage-'+str(j), image, color)
            tf,tn,th,ticks=ongoing.result()
            check(wait_idle(get)-before==2 and n-hit>=938, 'bad finish workload')
            with open('end.jsonl','a') as f:
                print(json.dumps(dict(j=j,limit=limit,first_ms=first,text_last_ms=(ticks[-1]-t0)*1000,
                                    ended_before_img=ticks[-1]<arr[0],alive_at_submit=ticks[-1]>t0)),file=f)
        guard()
        # Only rank logs can establish which phase was interrupted.
        for label, cut in [('early', args.cancel_ms), ('tower', 260), ('boundary', 710), ('started', 'after')]:
            image = panel(rng, 'red')
            ongoing = start_text('ongoing-' + label, label + '. ', 384)
            stream(label, COUNT, image, limit=2048, cancel=cut)
            ongoing.result()
            wait_idle(get)
            picture('probe-' + label, panel(rng, 'blue'), 'blue')
            wait_idle(get)

        image = panel(rng, 'red')
        ongoing = start_text('resident', 'Final run. ', 768)
        photo = pool.submit(picture, 'photo', image, 'red')
        time.sleep(.1)
        stream('third', 'Reply only with OK.', expected='ok')
        photo.result()
        ongoing.result()
        wait_idle(get)

        # Disjoint vertical positions exercise the first and last image page.
        prompt = ('Read the two four-digit numbers. Only output the top number then the bottom number '
                  'separated by one space.')
        for top, bottom in [('3724', '8693'), ('5286', '1842')]:
            img = digit_panel(font, top, bottom)
            expected = top + ' ' + bottom
            ongoing = start_text('ref-' + top, 'Example ' + top + '. ', 384)
            _, n, hit, _ = stream('ocr-' + top, prompt, img, expected=expected)
            check(n - hit >= 938, 'not cold')
            ongoing.result()
            wait_idle(get)
            _, n2, hit2, _ = stream('repeat-' + top, prompt, img, expected=expected)
            check(n2 == n and hit2 >= n - 2, 'bad repeat')
            wait_idle(get)
        print('PASS: mixed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--base', required=True)
    ap.add_argument('--iters', default=11, type=int, help='timed distinct images, excluding the first red/blue pair')
    ap.add_argument('--mixed', action='store_true', help='also submit a cold image during ongoing text generation')
    ap.add_argument('--cancel-ms', type=int, default=60, help='close this long stream after message_start + N ms')
    ap.add_argument('--seed', type=int, default=119903)
    ap.add_argument('--images-only', action='store_true', help='skip disconnect and concurrent checks')
    ap.add_argument('--pairs', action='store_true', help='repeat the concurrent workload and run safety probes')
    args = ap.parse_args()
    if sum((args.images_only, args.mixed, args.pairs)) > 1:
        ap.error('choose at most one of --images-only, --mixed or --pairs')
    rng = random.Random(args.seed)
    url = urlsplit(args.base)
    if (url.scheme != 'http' or url.hostname not in ('127.0.0.1', '::1') or url.username is not None
            or url.path.rstrip('/') not in ('', '/v1') or url.query or url.fragment):
        ap.error('use a loopback HTTP endpoint with optional /v1 suffix')
    if not 1 <= args.iters <= 100 or not 0 <= args.cancel_ms <= 2000:
        ap.error('require 1..100 iterations and 0..2000 ms cancel delay')

    def client():
        return closing(http.client.HTTPConnection(url.hostname, url.port, timeout=120))

    def get(path):
        with client() as c:
            c.request('GET', path)
            with c.getresponse() as r:
                check(r.status == 200, f'{path}: HTTP {r.status}')
                return r.read()

    model = json.loads(get('/v1/models'))['data'][0]['id']
    tag = "rc3-1219q-1568"

    def stream(label, question, image=None, limit=16, expected=None, ready=None, cancel=None):
        content = ([image] if image else []) + [dict(type='text', text=question)]
        payload = json.dumps(dict(model=model, system='Test ' + tag, temperature=0,
                                  thinking={'type': 'disabled'}, max_tokens=limit, stream=True,
                                  messages=[dict(role='user', content=content)])).encode()
        print("input", label, hashlib.sha256(payload).hexdigest(), flush=True)
        text, arrivals, usage = '', [], None
        started = ended = False
        with client() as c:
            t0 = time.monotonic()
            c.request('POST', '/v1/messages', payload, {'Content-Type': 'application/json'})
            with c.getresponse() as r:
                check(r.status == 200, f'{label}: HTTP {r.status}')
                for line in r:
                    if not line.startswith(b'data:'):
                        continue
                    event = json.loads(line[5:])
                    kind = event['type']
                    check(kind != 'error', f'{label}: error event')
                    if kind == 'message_start':
                        started = True
                        if cancel is not None and cancel != 'after':
                            time.sleep(cancel / 1000)
                            print(f'{label}: closing stream at {(time.monotonic()-t0)*1000:.1f} ms', flush=True)
                            return
                    elif kind == 'content_block_delta' and event['delta']['type'] == 'text_delta':
                        delta = event['delta']['text']
                        if delta:
                            arrivals.append(time.monotonic())
                            if cancel == 'after':
                                print(label, 'disconnect after first delta')
                                return
                            text += delta
                            if ready is not None and len(arrivals) == 8:
                                ready.set()
                    elif kind == 'message_delta':
                        usage = event['usage']
                    elif kind == 'message_stop':
                        ended = True
        check(started and ended and cancel is None and arrivals and usage, f'{label}: incomplete response')
        if expected:
            check(text.strip().lower().rstrip('.') == expected, f'{label}: expected {expected}, got {text[:60]!r}')
        if label.startswith(('text-', 'finish-')):
            import re
            nums=list(map(int,re.findall(r'[0-9]+',text)))
            good=len(nums)>=5 and nums[:-1]==list(range(1,len(nums)))
            print('series',label,len(nums),good,flush=True)
        print('digest', label, hashlib.sha256(text.encode()).hexdigest(), flush=True)
        cached = usage['cache_read_input_tokens']
        prompt = usage['input_tokens'] + cached
        first = 1000 * (arrivals[0] - t0)
        print(f'{label}: first_text_ms={first:.2f} prompt={prompt} cached={cached} output={usage["output_tokens"]}',
              flush=True)
        gap = max((b - a for a, b in zip(arrivals, arrivals[1:])), default=0.0)
        print("time", label, round((time.monotonic() - t0) * 1e3, 3), round(gap * 1e3, 3))
        return first, prompt, cached, arrivals

    def picture(label, image, color):
        return stream(label, 'What color fills the image? Reply with one word: Red or Blue.', image, expected=color)

    if args.pairs:
        pairs(args, rng, get, stream, picture)
        return

    red, blue = panel(rng, 'red'), panel(rng, 'blue')
    _, n, _, _ = picture('cold-red', red, 'red')
    _, nw, hit, _ = picture('exact-repeat', red, 'red')
    check(nw == n and hit >= n - 2, 'exact re-send failed to reuse image KV')
    _, nb, hit, _ = picture('same-size-change', blue, 'blue')
    check(nb == n and hit <= n - 938, 'changed image reused stale image KV')
    times = []
    for i in range(args.iters):
        color = ('red', 'blue')[i % 2]
        first, size, hit, _ = picture(f'fresh-{i+1}', panel(rng, color), color)
        check(size == n and hit <= n - 938, 'fresh image unexpectedly reused image KV')
        times.append(first)
    print(f'fresh first_text_ms: median={statistics.median(times):.2f} min={min(times):.2f} max={max(times):.2f}',
          flush=True)
    picture('small-image', panel(rng, 'red', 96, 96), 'red')

    if args.images_only:
        print("PASS: image checks only")
        return
    count = COUNT
    if args.mixed:
        image = panel(rng, 'blue')
        ready = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            ongoing = pool.submit(stream, 'resident-text', count, limit=768, ready=ready)
            check(ready.wait(15), 'no active text stream')
            start = time.monotonic()
            picture('during-text', image, 'blue')
            end = time.monotonic()
            _, _, _, ticks = ongoing.result()
        gaps = visible_gaps(ticks, start, end)
        print(f'mixed: visible_delta_gaps={len(gaps)} max_gap_ms={max(gaps):.2f} '
              f'text_still_streaming_after_image={ticks[-1] > end}', flush=True)

    stream('cancel-image', count, panel(rng, 'red'), limit=2048, cancel=args.cancel_ms)
    stream('after-cancel-text', 'Reply only with OK.', expected='ok')
    picture('after-cancel-image', panel(rng, 'blue'), 'blue')
    get('/health')
    print('PASS: single-image replay, replacement, fresh encodes and post-disconnect probes')


if __name__ == '__main__':
    main()
