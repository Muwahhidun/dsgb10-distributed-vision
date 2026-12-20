# Native Vision for Mia TP4

This document describes the four-rank integration. Paths below refer to the assembled source tree. Use an isolated test environment and a fresh session store.

## Provenance and boundary

- Mia 1.6 at `b338f887` with the local early-listen version of #18, #26 (off), #40 (DMR) and #46 (prefill scratch). [Comparison settings](../../tests/fixture-vision.sh) retain the 9.17 GiB ceiling per rank. Check the actual session store allocation after startup.
- [Jason's v1.6.0-rc.2](https://github.com/jasonchen18616/dsgb10/tree/5e36107bf98804ee320096acedd5f3ead39ca5b0/ds41f-4xgx10-switchless) supplies engine/vision, frontend/src/vision_preproc.rs and tools/vision/pack_native.py. The CUDA adapter uses the same workspace sizing and stream order. See [the upstream license](../engine/vision/LICENSE.jason).
- The public API and session selection follow the base recipe. The scheduler has additional Vision paths. This port uses a private extension between matched dsfront and rank-0 binaries. Python remains the default. Both native modes handle inline images, public HTTP(S) media and sampled clips. Remote Vision and #18's Python warmup remain on the default backend.
- Build with `-DDSGB10_NATIVE_VISION=ON` for native encoding. The launcher selects this for native or native-paged with `VISION=1` with a readable `VISION_NATIVE_MANIFEST` on rank 0. No automatic fallback. The frontend receives `--vision-addr native`. Use matching binaries and a fresh disk/session namespace for each backend and weights revision.

## Experimental hybrid encoding on TP4

[RC3 CUDA source](https://github.com/jasonchen18616/dsgb10/tree/6baf022cd4a49af4e9cff0d2f2142568735f0fcd/ds41f-4xgx10-switchless/engine/vision)
supplies vision.cu, vision.h and vision_kernels.cuh under [MIT](../engine/vision/LICENSE.jason).
The pager, DATA scheduling and session policy remain local. Build all four ranks from
the same tree. Keep the existing native-paged, DATA=1 and RING=1 configuration.
Set DSGB10_VISION_SP4 on the launcher, outside ENGINE_EXTRA_ARGS.

| Value | Behavior |
|---|---|
| 0 (default) | Keep the local single-image encoder and distributed DATA batches. |
| 1 | Use SP4 on an eligible miss. |
| 2 | Also compare every output BF16 word with a local encode before cache insertion. Exclude from timings. |

Eligibility is computed per demand page after cache lookup and duplicate elimination.
Two or more distinct misses use DATA. One miss of at least 2048 patches can use SP4
even alongside cached history. Recheck the scheduler after source delivery. A decoder,
a second read, a pending admission, a resumed read, a layer owner or pending replay
keeps it local. Once dispatched, finish all collectives before observing cancellation.
A late arrival can therefore wait for the in-flight encode. A failed comparison rejects
the page. A rank failure requires group recovery. No fallback inside a collective.

For first acceptance use mode 2 on isolated sessions with fresh landscape, portrait,
odd-patch and duplicate inputs. Require actual SP4 log entries with result=ok,
no mismatches, unchanged DATA ordering, successful cancellation and retry.
Then compare 0 and 1 on identical inputs, separate session stores and warmed towers.
Record 11 fresh 1568x980 images individually, 43 fresh images together, exact retry,
one replacement, a small image, EXIF, video, active decode gaps and minimum RAM.
Inspect actual dispatch per page. A 43-image request can end in a single-miss page.
Keep mode 0 until the candidate passes on hardware. Restore the original release
and its sessions after the comparison.

Run the [loopback probe](../../tests/sp4.py) from the repository root on the isolated
test endpoint. Use the same seed across builds. Compare input hashes before timings.
Inspect rank 0 logs separately to confirm dispatch, cancellation and verification.

~~~sh
python3 tests/sp4.py --base http://127.0.0.1:18889/v1 --iters 3 --images-only
# After a fresh start for each timing mode
python3 tests/sp4.py --base http://127.0.0.1:18889/v1 --iters 11 --mixed
~~~

## Experimental local encoding during text decode

The default is `DSGB10_VISION_OVERLAP=0`. Set it to 1 with DATA, GPU ring and
native-paged enabled. Every rank checks the mode. Keep SP4 on auto in both
test arms. This experiment targets the local path used when a text stream is
active. It does not change idle SP4, multi-image DATA or the prefill slicer.

For a first page with one source of at least 2048 patches, one resident
decoder and no other read, waiting admission, owner, replay or resume,
the serving thread may lend its tower to a single worker. Weaving must be
enabled. Only the serving thread consumes the image ticket, updates the
cache, publishes rows and submits ring commands. The worker selects the
same CUDA device and uses the existing nonblocking ViT stream. The serving
thread checks completion every 2 ms between decode turns. Each turn can
take longer. Cancellation and shutdown stop new turns and wait for the
worker before releasing or reusing its buffers. GPU time can overlap text
decode, so avoid adding elapsed times from these stages.

Mode 2 also lends one speculative decode step after each drained chunk
of a successfully overlapped read, including the boundary before a separate
CED replay. The current read retains its image rows. Only its single resident
peer may run. A pending admission, cancellation or shutdown suppresses the
turn. Fused tails must finish together. Without speculative decoding mode 2
uses the mode 1 schedule. Check for positive vision yield events in rank 0.

For a GPU comparison use separate cold stores and identical seeds. Run
`python3 /path/to/tests/sp4.py --base http://127.0.0.1:18889/v1 --pairs --iters 7 --seed 51891`
in a new directory per mode on the isolated head. Use the Python environment
with Pillow and DejaVu Sans Bold. The first pair (i=0) is warmup. Keep it
separate. Match input and output digests between modes. The reported gap
is the largest interval between visible text deltas straddling or within the
image request. For one quick check, use `--mixed` instead of `--pairs`. Check for
`vision overlap: turns=` with a positive count on eligible requests. Record
both the largest visible text gap and the first visible image response.
Also test a second arrival, disconnect during encode, recovery, cache,
reordered images, large batches and memory pressure. Single-image idle
latency does not establish mixed-load safety or performance.

## Images and videos in native modes

Use structured parts in the user message on `/v1/chat/completions`. Plain links inside text are not fetched. This extension does not alter gateway policies, client attachment formats or the Responses API.

```json
[
  {"type":"image_url","image_url":{"url":"https://example.org/photo.png"}},
  {"type":"video_url","video_url":{"url":"https://example.org/clip.mp4","max_frames":8}},
  {"type":"text","text":"Describe the differences in time order."}
]
```

- Both fields also accept base64 data URLs with the corresponding image or video type. The loader in `frontend/src/media.rs` adapts Jason RC2's public address checks and certificate lookup. Hyper uses a validated socket for each hop. URLs with credentials, private destinations and HTTPS downgrades are rejected. No client headers are forwarded. The system CA bundle or `SSL_CERT_FILE` must be available.
- Each fetch has 20 seconds including up to five redirects. Four fetches may run concurrently. Inputs are limited to 32 MiB per image and 128 MiB per clip. Existing request body, image count, source storage and row limits also apply. Base64 increases the HTTP body size.
- Set `VISION_PYTHON` to an absolute path with PyAV (tested with 18.1.1) and Pillow, or use automatic detection. Direct dsfront launches need `--video-python /path/to/python --video-script /path/to/tools/vision/video_frames.py`. The launcher supplies these flags. Stills use Rust alone. Clips use a short-lived CPU subprocess with stdin, no PyTorch and no audio analysis. The GPU encoder, paging, content-based caching and distribution are unchanged.
- The worker accepts one request at a time (busy returns 503), up to 60 seconds per clip, up to 4096 × 2160 visible pixels per source frame and 64 MiB total decoder output per request. It samples up to 32 frames per clip by default. Existing stills consume slots first. Clips share the remaining image budget equally. Timestamped JPEGs keep their positions in the message.
- Run the commands below from `frontend` with `VISION_PYTHON` set. Optionally point `VISION_PACKET_TEST` to the compiled C++ packet checker. The second test needs stable public URLs in `TEST_IMAGE_URL` and `TEST_VIDEO_URL` with three distinct video frames. Never use private documents.

```bash
cargo test --locked --lib mp4_to_native_pages -- --ignored
cargo test --locked --lib remote_inputs -- --ignored
```

## Data flow

The high bit of the little-endian image count selects patches. The unchanged span table is followed by one little-endian pair of u32 grid dimensions per image, each immediately followed by h × w × 588 BF16 values. Both sides check shape and length. Older readers reject the tagged count. The native SHA-256 domain separates image identities from Python's, truncated to Mia's 64-bit span field.

Rank 0 reserves the encoder and staging buffers before sizing the session pool. The I/O thread validates the packet. The serving thread encodes only the images required after Mia's existing prefix decision. The log records preparation time before the normal broadcast. A CUDA error during encoding is fatal to the rank in this prototype.

## Eager mode cancellation and encoded row reuse

The serving thread uses a bounded RAM cache adapted from [Jason RC2](https://github.com/jasonchen18616/dsgb10/blob/5e36107bf98804ee320096acedd5f3ead39ca5b0/ds41f-4xgx10-switchless/engine/server/vision_cache.h). The SHA-256 helper in engine/common is from the same revision under [MIT](../engine/vision/LICENSE.jason). Rank 0 owns the only cache for the lifetime of its server and tower. Restart with a fresh session namespace when changing weights or preprocessing.

1. Filter spans covered by KV. A partial overlap still requires the whole image.
2. For each remaining image, use the complete SHA-256 of validated BF16 patch bytes plus both grid dimensions. Copy a hit into the ordered output. On a miss, run the tower and save only a fully completed image. Prompt text, session IDs, offsets and truncated span hashes do not identify cache entries.
3. Check cancellation between images, before each encode, after it and before issuing kCmdImages. Early cancellation runs the normal end-of-read cleanup, including on resume. It skips image publication and prefill. After issue, all peers must complete both payload transfers. A running CUDA operation cannot be interrupted here.

The launcher forwards the existing VISION_CACHE_MB to DSGB10_VISION_CACHE_MB for native mode. Zero disables the row cache. Frontend source identity is still computed. The upper bound is the smaller of this budget in MiB and 55,000 rows (537.11 MiB of BF16 data), with at most 4,096 entries and least-recently-used eviction. Direct engine launches without the variable use the row cap. Rank 0 discounts the lazy payload budget before agreeing on session storage. Entry metadata, the input, the contiguous send buffer and model staging still take additional memory. Check the actual session store after startup.

The log counts hits, hit_rows, encoded and cache_rows after KV filtering. A cancelled encode that finished on GPU counts as encoded even if discarded. The frontend still prepares and sends all patches. This stage omits RC2's lookup protocol, leases, paging and disk tier. Cache hits avoid encoder work but still need row broadcasts for a changed prompt. Verify real latency and peak memory separately.

## Demand paging

Use `VISION_BACKEND=native-paged` with the same manifest and build settings as `native`. Default `pytorch` and eager `native` remain available. Match dsfront and the engine. There is no protocol negotiation or silent fallback. The public API and image limits are unchanged.

Adapted from Jason RC2's `vision_paged.rs` and `vision_pager.h` under the license above. Bit 30 of the private image count selects a table of 40-byte source records following the spans. Bit 31 is reserved for eager patches. Each source carries two u32 grid dimensions and the full versioned SHA-256. The frontend keeps deduplicated compressed inputs until DONE or cancellation, with a shared 512 MiB capacity bound for those buffers. This bound excludes request parsing and other scratch space. Only a trusted local frontend may provide these identities. The engine cannot verify the original compressed bytes from BF16 patches.

Rank 0 checks the KV boundary, then the RAM cache using the source digest and grid in a separate key domain. On a miss it sends VisionNeed (0x86). The frontend decodes that image on a blocking worker and returns VisionSupply (0x08). Both include a request ID, a per-connection ticket and an ordinal. Late tickets are discarded. The wait checks cancellation every 25 ms and times out after 30 seconds. A full valid image is eligible for caching, even when only part of its rows is published for a chunk. A cache too small to hold that image may require a repeat pull across a page boundary. Keep the final 128 positions available for CED replay.

The single-encoder path serializes pulls and GPU encoding on the serving path. Mia still schedules an image read that needs rows as a whole. The port has no background page prefetch or disk tier. A miss can block other work and the cold path may regress. Collect per-page prepare_ms (inclusive of supply_ms and encode_ms), issue_ms, bounds_ms, payload_ms and set_ms. Sum patch_bytes and feature_bytes separately. Boundary cache hits count intersections, not unique images. The leader's timings do not prove completion on all follower GPUs.

## Feature transport independent of the encoder

Set `DSGB10_VISION_RING` in the launcher configuration or environment. The launcher passes it through the engine arguments. Do not duplicate it in ENGINE_EXTRA_ARGS. The public API, dsfront, the tower, and cache policy do not select the transport. Rebuild and deploy matching rank binaries together. Older followers will wait for host payloads if mixed with a new GPU sender.

| Setting | Feature transfer | Use |
|---|---|---|
| 0 (default) | Mia host sockets in pieces of up to 64 KiB | Baseline and rollback |
| 1 | Jason RC2 mapped GPU ring, up to 2 MiB per chunk bounded by channel capacity | Timing after verification |
| 2 | Same ring, plus SHA-256 agreement across ranks and comparison to the original root data | Diagnostic only, fail-stop on mismatch |

The engine accepts the three literal values. Rank zero specifies the selected flags in each nonempty kCmdImages command. The single-encoder path finishes preparing the image batch before issuing the command. Cancellation after this point must drain the same collectives on all ranks. Bounds still use host sockets. Empty clears never post data. For GPU transfers, Model::set_images drains readers before reuse, returns mapped storage and skips the follower CPU copy. Ring operations run on the model stream, synchronized before hashing or reuse. The proxy still moves equal-sized contributions, including zeros from followers. Chunk counts do not measure throughput or physical link volume.

The mapped specialization comes from [Jason RC2](https://github.com/jasonchen18616/dsgb10/tree/5e36107bf98804ee320096acedd5f3ead39ca5b0/ds41f-4xgx10-switchless/engine/comm) under [MIT](../engine/vision/LICENSE.jason). The original allgather remains the non-broadcast specialization. We retain Mia's host transfer as a control. Logs separate issue_ms, bounds_ms, payload_ms, set_ms and check_ms. In GPU mode set_ms precedes payload_ms. Compare the sum and time to first text, including the cost of any extra synchronization.

For an isolated four-rank run, first build ring_test and run the opt-in `vision` test on all four ranks with the same fleet and capacity. It checks mapped buffers, size boundaries, tail writes and slot reuse. Run the existing `correct` checks as well. Then validate real images in mode 2 before timing mode 1. Compare eager/0, paged/0 and paged/1 with fresh equivalent sessions. A full KV hit can skip image transfers, so include changed text with all 43 images unchanged, a replacement, early and mid-transfer cancellation followed by a short request, and the long parallel text case. Verify all ranks use the same build and that memory, session capacity and numerical quality are acceptable. Restore mode 0 on all ranks for rollback.

## Experimental whole-image distribution

`DSGB10_VISION_DATA=0` keeps the single-encoder path. Set it to `1` only with
`VISION=1 VISION_BACKEND=native-paged DSGB10_VISION_RING=2` for verification.
Switch the ring to 1 for timing after verification. Use one matching build on all
four ranks. Stage the same native manifest and packed weights at the same absolute
path on every node before starting. The launcher checks the local path only.
Each process checks weight bytes against the manifest and compares both SHA-256
digests with peers before sizing the session store. To disable distributed scheduling set OVERLAP, SP4 and DATA to
0 on all ranks and restart. The default Python path and HTTP API are unchanged.

This adapts [Owen's data mode](https://github.com/christopherowen/spark-ds41f/blob/759419e964f76b9df154a9828ebe1dd3760687a4/packages/spark_ds41/spark_ds41/model/tilelang_vision.py#L811-L869)
and the [vLLM assignment rule](https://github.com/vllm-project/vllm/blob/f07ca06331e194be6b7ef56504f38a0f258535ee/vllm/model_executor/models/vision.py#L326-L390)
to Jason's single-image CUDA encoder. Each rank holds a full tower. Allow an extra
98.094 MiB of fixed mapped exchange buffers per rank in addition to the tower,
encoder buffers, model and session store. Only rank zero owns the row LRU.

- Per page, rank zero reuses cached rows and groups duplicate misses by full key.
  Zero or one distinct miss stays on the old publication path. Otherwise, largest
  grids go first to the least loaded rank by patch count, ties to the lowest rank.
- One wave takes up to one image per rank. Rank zero pulls all required inputs
  sequentially before issuing the command. Its own patches stay local. The packed
  remote patches go to every rank via GPU broadcast. Each rank encodes only its
  assigned image. A single padded AllGather per wave includes idle ranks.
- Cached runs travel once at page start. Each rank places its gathered rows at
  the original offsets, clipping boundary spans and preserving Jason's separators.
  No second broadcast of newly encoded rows. Readers wait for the full page.
  Cancellation drains an issued wave. Only completed images can enter the LRU.
  The normal clear command discards an interrupted page before reuse.
- Ring 2 checks exchanged inputs, gathered outputs and the final page. This
  catches transport divergence but cannot establish numerical equivalence
  with the single-encoder path. Compare actual outputs separately.

Compare `total_ms` per page, time to first text and session capacity. With
`waves>0`, `prepare_ms` includes the distributed commands. The leader's
`wait_ms` is part of `encode_ms`. Do not sum overlapping timers. Padded
traffic and serialized pulls can offset compute gains. Check cold and warm
1/4/43-image inputs, one replacement, OCR and colour accuracy, early and
mid-wave cancellation, recovery and a concurrent long text before deployment.

## CPU checks from repository root

```bash
bash tests/native_vision_config.sh
cd ds41f-4xgx10-switchless
work=$(mktemp -d)
c++ -O2 -std=c++20 -Iengine engine/server/tests/vision_packet_test.cpp -o "$work/packet"
"$work/packet"
c++ -O2 -std=c++20 -Wall -Wextra -Werror -Iengine engine/server/tests/native_rows_test.cpp -o "$work/rows"
"$work/rows"
c++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -Iengine engine/server/tests/vision_pager_test.cpp -o "$work/pager"
"$work/pager"
c++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -Iengine engine/server/tests/vision_data_test.cpp -o "$work/data"
"$work/data"
(cd frontend && VISION_PACKET_TEST="$work/packet" cargo test --locked)
python3 -m unittest discover -s tools/vision -p 'test_e*.py'
```

The packet tests use synthetic PNGs, including a 43-image batch. The separate row test substitutes a deterministic CPU encoder. It covers cold and warm calls, replacement, different grids, duplicates, prefix boundaries, eviction, disabled caching, cancellation and retry. Neither test runs the GPU or ring.

## Next GPU checks on an isolated test system

Build both modes. Prepare a manifest from the matching HF checkpoint using `python3 tools/vision/pack_native.py --model-dir "$CHECKPOINT" --out "$TEST_DIR/vision_weights"`. Run `test_vision selftest` and compare `test_vision golden` against PyTorch rows before any TP4 run. Check red/blue replacements, EXIF, JPEG, odd dimensions, one and 43 images. Measure cold and warm runs with identical prompts, removal and replacement of images, parallel text, cancellation, per-rank memory and session capacity. Record CPU preparation, rank-0 encode, broadcast and TTFT separately. Compare against the same Mia baseline. Evaluate paging and parent-session changes independently.

## Reference comparison

Run from `ds41f-4xgx10-switchless` using an environment with PyTorch, NumPy and Pillow. No model weights or network are needed for the CPU checks.

```bash
(cd frontend && cargo build --locked --example vision_fixture)
python3 -m unittest discover -s tools/vision -p test_compare_native.py
python3 tools/vision/compare_native.py --helper frontend/target/debug/examples/vision_fixture
```

The same eight generated inputs go through Mia's EXIF normalization and reference image processor, and through dsfront's Rust code. The comparison checks the ViT grid, language-model grid, row count and each BF16 value. A different JPEG decoder may change individual pixels. Inspect any differences separately from the tower comparison.

Only on an isolated GB10 after building the CUDA targets and packing the matching weights, run the following from the same directory. The reference also needs safetensors and the original checkpoint's inference directory. Use a private test directory for output.

```bash
engine/build/vision/test_vision selftest --layers 1 --grid 5 7
python3 tools/vision/compare_native.py --helper frontend/target/debug/examples/vision_fixture \
  --model "$CHECKPOINT" --encoder engine/build/vision/test_vision \
  --manifest "$TEST_DIR/vision_weights.manifest" > "$TEST_DIR/comparison.jsonl"
```

The GPU check reports the CUDA tower versus PyTorch with common input and the complete native path versus Mia with independent preprocessing. Report every difference outside the upstream golden check tolerances (absolute 0.05, relative 0.02), maximum absolute error, relative L2 error and minimum cosine similarity. Delimiter rows must match exactly. Truncated output or any nonfinite value fails the comparison. GPU timings from separate processes do not measure TP4 throughput. This check does not exercise the serving thread, ring broadcast or full model.
