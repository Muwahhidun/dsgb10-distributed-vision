# Mixed workloads on a four-GB10 switchless ring

Measurements from 19–20 December 2026 on the Mia v1.6 integration with native paging, GPU ring, DATA, automatic SP4 and `DSGB10_VISION_OVERLAP=2`. The two series used synthetic inputs and separate cold stores. All 240 measured requests completed. Times include client-visible streaming. Rounding is for display.

Run `python3 benchmarks/summary.py` from the repository root to recompute nearest-rank p95, maxima and medians using only the two CSV files. Each row represents one pair.

## One fresh image during text generation

[60 measured pairs](single.csv) after one warm-up. Send a 1568×980 PNG for a color question 0, 450 or 1,800 ms after the eighth visible fragment of a 768-token text stream. Each delay occurs 20 times. The gap for a pair is the longest interval between visible text fragments that intersects the image request. TTFT starts at image submission and stops at first visible text. The pair timer starts with the text request.

| Metric | Median | p95 | Maximum |
| --- | ---: | ---: | ---: |
| Largest text gap per pair | 118.31 ms | 124.54 ms | 127.71 ms |
| Image TTFT | 987.21 ms | 1,001.23 ms | 1,002.93 ms |
| Pair completion | 4.437 s | 4.596 s | 4.625 s |

Warm-up gap was 279 ms. All measured pairs had three decode turns during encoding and two additional steps at positions 512 and 969. Text output hashes matched across the series. Prompt KV hits were zero.

[Earlier observations](https://github.com/jasonchen18616/dsgb10/issues/1#issuecomment-7872614386) included an individual 689 ms gap before the integration. A separate same-binary comparison with seven warmed pairs per mode reduced median worst gap from 281 ms in mode 1 to 110 ms in mode 2, at the cost of increasing image TTFT from 919 to 997 ms. We have no matched 60-pair off/on comparison.

## Long text and 43 fresh images

[60 measured pairs](batch.csv). Each pair combines 209,503 input tokens of synthetic text and a second request with 43 new 1280×720 PNGs (24,912 input tokens). Both clients expect `OK` with temperature 0, reasoning off and up to 12 output tokens. Offset is scheduled image submission relative to text. Pair time starts at the first submission, includes the offset and ends when both replies finish.

| Offset | Previous median pair | Median pair | Median image TTFT | Pairs overlapping |
| --- | ---: | ---: | ---: | ---: |
| +120 ms | 20.925 s | 20.872 s | 6.181 s | 20/20 |
| +3 s | 20.936 s | 20.863 s | 5.927 s | 20/20 |
| −7 s | 22.438 s | 22.421 s | 5.490 s | 0/20 |

All 120 answers matched. Zero prompt KV hits, 2,580 images encoded. Pair median / p95 / max were 20.913 / 22.440 / 22.454 s. The [earlier distributed baseline](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/issues/52#issuecomment-7865655895) had a 20.965 s median. The builds differed and this path uses DATA. The small timing difference does not isolate an overlap gain. All image-first requests completed before the text arrived.

## Reproduce

Use an isolated, otherwise idle test endpoint on loopback. These clients assume direct access without authentication. Keep the service private. Use fresh stores, start each run in a new empty directory and watch memory, temperature, process restarts and the request queue separately. The public clients omit deployment-specific telemetry and lifecycle scripts. Create a file named `STOP` in the run directory to stop before the next pair.

Set `TREE` to the absolute path of the assembled source, `PROJECT` to this repository and `PORT` to your isolated frontend port. The single-image client uses Messages, Pillow and DejaVu Sans Bold in its standard Linux location. It also runs cancellation, recovery, cache, late-arrival and OCR probes. Confirm the actual path and cancellation phase in rank logs.

```bash
python3 "$TREE/tests/sp4.py" --base "http://127.0.0.1:$PORT/v1" --pairs --iters 60 --seed 51891
```

Pair 0 in `mix.jsonl` is warm-up. The batch client uses Chat Completions. Run in a separate fresh environment. Choose either 3 for smoke testing or 60 for the series.

```bash
python3 "$PROJECT/benchmarks/batch.py" --port "$PORT" --pairs 60
```

The client prints request hashes before sending each pair and writes `batch-run.csv`. The released generator reproduced all 120 original request-body hashes with CPython 3.12.3, Pillow 13.0.0 and zlib 1.3 on the test host. Pillow fonts, compression libraries and model IDs can change hashes. For a meaningful A/B comparison use matching clients and verify both input hashes between arms.

### Optional frontend media tests

These tests share one decoder permit. Running them in parallel can give `video decoder busy`. Run serially. The remote case fetches public test media, so skip it on offline hosts. Use the same PyAV/Pillow Python as the test environment.

```bash
cd "$TREE/ds41f-4xgx10-switchless/frontend"
VISION_PYTHON="$(command -v python3)" \
TEST_IMAGE_URL=https://raw.githubusercontent.com/github/explore/main/topics/rust/rust.png \
TEST_VIDEO_URL=https://interactive-examples.mdn.mozilla.net/media/cc0-videos/flower.mp4 \
cargo test --locked native_video::tests -- --ignored --test-threads=1
```

### Cancellation and reuse

See the [49-image interruption tests](https://github.com/jasonchen18616/dsgb10/issues/1#issuecomment-7872046647) and [implementation discussion](https://github.com/jasonchen18616/dsgb10/issues/1#issuecomment-7883302991). On disconnect the frontend keeps a candidate session. Actual reuse depends on matching image identities, token IDs, tokens already fed into the model, available restart state and the reuse policy. The client discarded partial tool JSON before dispatch. Interrupting an already executing external tool was outside this test.
