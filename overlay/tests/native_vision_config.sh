#!/usr/bin/env bash
# No network, lifecycle calls, live fleet or private config.
set -eu
cd "$(dirname "$0")/.."
source scripts/common.sh
unset VISION_BACKEND VISION_CACHE_MB DSGB10_VISION_RING DSGB10_VISION_DATA DSGB10_VISION_SP4 DSGB10_VISION_OVERLAP
source scripts/config.sh
detect_listen_addrs() { echo 127.0.0.1; }
resolve_fleet_file() { echo unused; }
VISION=1
VISION_PYTHON=/bin/bash  # argv check only
VISION_HOST=""
VISION_NATIVE_MANIFEST=""
VISION_MAX_IMAGES=50
[[ "$VISION_BACKEND" == pytorch ]]
source tests/fixture-vision.sh
build_service_env
original=$DSGB10_ENGINE_ARGS
[[ "$DSGB10_VISION_RING" == 0 && "$original" == *"--setenv DSGB10_VISION_RING=0"* ]]
[[ "$original" == *"--session-gib 9.17"* && "$original" == *"DSGB10_PF_W2_DMR=1"* ]]
[[ "$original" == *"DSGB10_PF_SCRATCH=1"* && "$original" != *"DSGB10_PROXY_YIELD_US="* ]]
[[ "$original" == *"$ENGINE_EXTRA_ARGS" && "$original" != *DSGB10_VISION_WEIGHTS* ]]
[[ "$DSGB10_FRONT_ARGS" == *"--vision-addr 127.0.0.1:"* ]]
[[ "$DSGB10_FRONT_ARGS" != *"--video-"* ]]
refuse() {
  if (validate_vision_backend) 2>/dev/null; then echo "accepted invalid backend" >&2; exit 1; fi
}
VISION_BACKEND=unknown
refuse
VISION_BACKEND=native
refuse
VISION_NATIVE_MANIFEST=/bin/bash  # existing path for argument validation only
VISION_HOST=test
refuse
VISION_HOST=""
VISION_MAX_IMAGES=101
refuse
VISION_MAX_IMAGES=50
build_service_env
[[ "$DSGB10_FRONT_ARGS" == *"--video-python /bin/bash --video-script $ENGINE_DIR/tools/vision/video_frames.py "* ]]
[[ "$DSGB10_FRONT_ARGS" == *"--max-images 50 --vision-addr native "* ]]
[[ "$DSGB10_ENGINE_ARGS" == *"--setenv DSGB10_VISION_WEIGHTS=/bin/bash $ENGINE_EXTRA_ARGS" ]]
[[ "$DSGB10_ENGINE_ARGS" == *"--setenv DSGB10_VISION_CACHE_MB=1024 "* ]]
for VISION_CACHE_MB in -1 1.5 1000000000 '' '1 --setenv FOO=1'; do refuse; done
for VISION_CACHE_MB in 0 256; do
  build_service_env
  flags=" --setenv DSGB10_VISION_CACHE_MB=$VISION_CACHE_MB --setenv DSGB10_VISION_WEIGHTS=/bin/bash"
  [[ "${DSGB10_ENGINE_ARGS/"$flags"/}" == "$original" ]]
done
eager=$DSGB10_ENGINE_ARGS
VISION_BACKEND=native-paged
build_service_env
[[ "$DSGB10_FRONT_ARGS" == *"--video-python /bin/bash --video-script $ENGINE_DIR/tools/vision/video_frames.py "* ]]
[[ "$DSGB10_ENGINE_ARGS" == "$eager" && "$DSGB10_FRONT_ARGS" == *"--vision-addr native-paged "* ]]
for VISION_BACKEND in native-paged native pytorch; do
  DSGB10_VISION_RING=0
  build_service_env
  reference=$DSGB10_ENGINE_ARGS
  front=$DSGB10_FRONT_ARGS
  for DSGB10_VISION_RING in 1 2; do
    build_service_env
    [[ "$DSGB10_ENGINE_ARGS" == "${reference/DSGB10_VISION_RING=0/DSGB10_VISION_RING=$DSGB10_VISION_RING}" ]]
    [[ "$DSGB10_FRONT_ARGS" == "$front" ]]
  done
  for DSGB10_VISION_RING in -1 3 01 '' '1 --setenv FOO=1'; do refuse; done
done
DSGB10_VISION_RING=2
(ENGINE_EXTRA_ARGS="--setenv DSGB10_VISION_RING=1"; refuse)
VISION_BACKEND=native-paged
[[ "$DSGB10_VISION_DATA" == 0 && "$DSGB10_VISION_SP4" == 0 ]]
[[ "$DSGB10_VISION_OVERLAP" == 0 ]]
(DSGB10_VISION_OVERLAP=1; refuse)
(DSGB10_VISION_OVERLAP=2; refuse)
(ENGINE_EXTRA_ARGS="--setenv DSGB10_VISION_OVERLAP=1"; refuse)
(DSGB10_VISION_SP4=1; refuse)
(ENGINE_EXTRA_ARGS="--setenv DSGB10_VISION_SP4=1"; refuse)
for DSGB10_VISION_DATA in -1 2 01 '' '1 --setenv FOO=1'; do refuse; done
DSGB10_VISION_DATA=1
(VISION=0; refuse)
(VISION_BACKEND=native; refuse)
(VISION_BACKEND=pytorch; refuse)
(DSGB10_VISION_RING=0; refuse)
(ENGINE_EXTRA_ARGS="--setenv DSGB10_VISION_DATA=0"; refuse)
for DSGB10_VISION_RING in 1 2; do
  DSGB10_VISION_DATA=0
  build_service_env
  reference=$DSGB10_ENGINE_ARGS
  front=$DSGB10_FRONT_ARGS
  DSGB10_VISION_DATA=1
  for DSGB10_VISION_OVERLAP in -1 3 01 '' "1 --setenv FOO=1"; do refuse; done
  for DSGB10_VISION_OVERLAP in 2 1 0; do
    for DSGB10_VISION_SP4 in 0 1 2; do
      build_service_env
      flags=" --setenv DSGB10_VISION_DATA=1 --setenv DSGB10_VISION_SP4=$DSGB10_VISION_SP4 --setenv DSGB10_VISION_OVERLAP=$DSGB10_VISION_OVERLAP"
      [[ "${DSGB10_ENGINE_ARGS/"$flags"/}" == "$reference" && "$DSGB10_FRONT_ARGS" == "$front" ]]
    done
  done
  for DSGB10_VISION_SP4 in -1 3 01 '' '1 --setenv FOO=1'; do refuse; done
  DSGB10_VISION_SP4=0
done
DSGB10_VISION_DATA=0
VISION=0
build_service_env
[[ "$DSGB10_FRONT_ARGS" != *"--vision-addr"* && "$DSGB10_ENGINE_ARGS" != *DSGB10_VISION_* ]]
[[ "$DSGB10_FRONT_ARGS" != *"--video-"* ]]
echo "Vision configuration checks passed"
