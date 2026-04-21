#!/usr/bin/env bash
# Thin wrapper around `docker run` for the VibeVoice-7B TTS recipe.
#
# Usage:
#   ./run.sh smoke                  # 20-second Hebrew sanity check
#   ./run.sh synthesize [INPUT]     # full-document synthesis; INPUT defaults
#                                   #   to demo/the_case_for_sotam_hebrew.txt
#
# Knobs (env vars forwarded into the container):
#   CFG_SCALE                 default 1.3
#   INFERENCE_TIMESTEPS       default 10
#   SEED                      default 42
#   CHUNK_CHAR_TARGET         default 6700 (tuned for a slow Hebrew speaker)
#   CHUNK_CHAR_MAX            default 8500
#   LANGUAGE                  num2words locale; default "he", set "off" to skip
#   REF_AUDIO                 path inside container to the reference FLAC/WAV
#   SPEAKER_TAG               default "Speaker 1"
#   INTER_CHUNK_SILENCE_SEC   default 0.4
#   CROSSFADE_MS              default 20
#   TRIM_TOP_DB               default 40
#
# The hf_cache named volume persists the 18.7 GB VibeVoice-7B download
# between runs. First run downloads the weights, subsequent runs are instant.

set -euo pipefail

IMAGE="${IMAGE:-vibevoice-7b-tts-recipe:latest}"
VOLUME="${VOLUME:-vibevoice7b_hf_cache}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="${1:-smoke}"
shift || true

case "${MODE}" in
  smoke)
    PY_ENTRY=(smoke.py)
    ;;
  synthesize)
    PY_ENTRY=(synthesize.py)
    INPUT_SRC="${1:-${REPO_DIR}/demo/the_case_for_sotam_hebrew.txt}"
    cp -f "${INPUT_SRC}" "${REPO_DIR}/input.txt"
    ;;
  *)
    echo "unknown mode: ${MODE} (use 'smoke' or 'synthesize')" >&2
    exit 64
    ;;
esac

ENV_ARGS=()
for v in CFG_SCALE INFERENCE_TIMESTEPS SEED CHUNK_CHAR_TARGET CHUNK_CHAR_MAX \
         LANGUAGE REF_AUDIO SPEAKER_TAG INTER_CHUNK_SILENCE_SEC \
         CROSSFADE_MS TRIM_TOP_DB MODEL_ID; do
  if [[ -n "${!v:-}" ]]; then
    ENV_ARGS+=(-e "${v}=${!v}")
  fi
done

exec docker run --rm -t \
  --gpus all \
  --ipc=host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "${VOLUME}:/work/hf_cache" \
  -v "${REPO_DIR}:/work" \
  -w /work \
  "${ENV_ARGS[@]}" \
  "${IMAGE}" \
  "${PY_ENTRY[@]}"
