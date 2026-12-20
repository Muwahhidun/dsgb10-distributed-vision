# Distributed Native Vision for four DGX Sparks

A source overlay for [Mia's DeepSeek V4.1 Flash 1214 TP4 recipe, v1.6](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/tree/b338f887fa36a5d562d135f04c4b956a63e9d636). It combines Jason Chen's CUDA vision encoder with whole-image scheduling across four GB10s. The scheduler chooses a path after looking up image features, so a long conversation with dozens of screenshots may have only one image to encode.

**Measured on a switchless four-Spark ring.** With one fresh screenshot arriving during text generation, the median longest pause in that stream was **118 ms** across 60 warmed pairs. With 43 fresh images and a separate 209,503-token text prompt, median completion time for both was **20.91 s** over 60 pairs. These are different workloads. See [measurements and limitations](benchmarks/README.md) and [the two series reported to Mia](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/issues/52#issuecomment-7875348936).

## Which work runs where?

| Situation | Path |
| --- | --- |
| All features on the page are cached | Reuse rows without running the encoder. |
| One eligible large miss on an idle ring | **SP4** splits one image across four GPUs. |
| Several distinct misses on a page | **DATA** assigns whole images to the least-loaded rank, largest patch grid first. Results return to prompt order. |
| One eligible source arrives during a resident text decode | **OVERLAP=2** runs local encoding on a worker and lets the serving thread advance that text stream, including safe turns between pages with speculative decoding. |
| Another request arrives mid-batch | It waits for the outer scheduler. The serving thread finishes issued collectives and protects shared image rows. |

Read [the implementation notes](overlay/ds41f-4xgx10-switchless/docs/native-vision-port.md), [scheduler and routing predicates](overlay/ds41f-4xgx10-switchless/engine/server/vision_data.h), [page and cancellation handling](overlay/ds41f-4xgx10-switchless/engine/server/serve.cpp), and [the CUDA encoder](overlay/ds41f-4xgx10-switchless/engine/vision/vision.cu). The frontend handles inline images, public HTTP(S) media and sampled video frames. Video still uses Python and PyAV, with a single decoder slot per frontend.

## Reconstruct the source tree

Use a fresh directory, Git, tar and Python 3.10+. Run these commands from this repository's root. The assembler reads the pinned commit from the local Git object database, exports its tracked files and applies the replacement files under `overlay/`. It refuses an existing output directory. It does not import the source checkout's working files, start services or download weights.

```bash
git clone --no-checkout https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks.git ../mia-source
python3 assemble.py ../mia-source ../mia-native
bash tests/cpu.sh ../mia-native
python3 benchmarks/summary.py
```

The public overlay contains the changed files in full, including the Rust frontend, CUDA sources, launch integration, configuration tests and synthetic clients. The remaining files come from Mia commit `b338f887fa36a5d562d135f04c4b956a63e9d636`. Use that exact base. The tested combination includes the early-readiness changes derived from #18, the opt-in #26 waits (disabled), DMR fixes through #40 and #46 scratch reuse. The later weave experiment (#47) is excluded. See [provenance](CREDITS.md).

## Build and configure an isolated test system

Follow [Mia's prerequisites and four-node setup](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-4x-DGX-Sparks/blob/b338f887fa36a5d562d135f04c4b956a63e9d636/README.md) for the model, weights, network, CUDA and fleet. On a compatible build host, set `CHECKPOINT` to the matching HF checkpoint and `PACK_DIR` to a new absolute directory without spaces. Start from this repository’s root.

```bash
cd ../mia-native/ds41f-4xgx10-switchless
mkdir -p "$PACK_DIR"
python3 tools/vision/pack_native.py --model-dir "$CHECKPOINT" --out "$PACK_DIR/vision_weights"
cmake -S engine -B engine/build -DDSGB10_NATIVE_VISION=ON
cmake --build engine/build -j4
(cd frontend && cargo build --release --locked)
```

Deploy matching binaries and identical `vision_weights.bin` and `vision_weights.manifest` files at the same absolute paths on all four ranks. Each rank loads the tower. The private wire protocol requires matching frontend and engine builds. Use a fresh session store per configuration. Check available memory on every rank before enabling the model.

The recipe still defaults to the Python backend. For isolated evaluation add the following to the assembled recipe's own `scripts/local.sh` after configuring the fleet. Supply the actual absolute paths for your installation. Keep the frontend on loopback for these clients.

```bash
VISION=1
VISION_BACKEND=native-paged
VISION_NATIVE_MANIFEST="/absolute/path/to/vision_weights.manifest"
VISION_PYTHON="/absolute/path/to/venv/bin/python"
VISION_HOST=""
VISION_MAX_IMAGES=50
LISTEN_ADDRS=127.0.0.1
DSGB10_VISION_RING=1
DSGB10_VISION_DATA=1
DSGB10_VISION_SP4=1
DSGB10_VISION_OVERLAP=2
```

Run the verification modes first on a dedicated test ring. Set RING and SP4 to 2 for comparison, inspect rank logs for actual dispatch and mismatches, then return both to 1 for timing. For OVERLAP, 0 disables overlap, 1 overlaps local encoding and 2 also lends safe page turns. Keep the default 512 active weave rows and 76 ms for this comparison. The launcher handles the Vision settings directly. Avoid repeating them in `ENGINE_EXTRA_ARGS`.

### Tests

* [CPU test runner](tests/cpu.sh) requires Bash and a C++20 compiler. It checks launcher settings, packet layouts, caching, paging, cancellation, routing and the weave state model.
* For Python and Rust checks, install Pillow, NumPy, PyTorch, safetensors and PyAV (tested with 18.1.1) in a test environment and use a current stable Rust toolchain. Run `bash tests/cpu.sh ../mia-native --full` and `python3 -B tests/test_benchmarks.py`.
* [Optional media checks and stress clients](benchmarks/README.md) include remote URL tests, a single-image streaming test and a 43-image benchmark. Full GPU tests require an isolated fleet. No model or deployment credentials are included.

## Open questions

How long does a new text request wait if it arrives just after the first multi-image wave? Can a second read be admitted safely without replacing the first read's shared rows? The published timings cover ongoing decode and staggered starts. A deliberately triggered mid-wave arrival remains an open test.

Contributions with reproducible input shapes, scheduling flags and client-visible timings are welcome. Please keep prompts, API keys, hostnames and private traces out of issues.

[Credits and component licences](CREDITS.md) · [MIT](LICENSE) · [Upstream notices](NOTICE)
