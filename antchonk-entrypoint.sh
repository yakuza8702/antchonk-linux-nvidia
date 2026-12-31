#!/bin/sh
# antchonk-linux-nvidia entrypoint.
# Serves an existing NemoChonk Nano 95B-A7B GGUF with antchonk's ncx engine
# (sm_86 / RTX 30-series) through upstream Strata's bundled Python API server.
set -eu

APP=/opt/antchonk
TERMINAL=/opt/strata/terminal
PY="$TERMINAL/python/bin/python3"
STATE=/data/state
mkdir -p "$STATE"

# Debug / inspection escape hatches
if [ "${1:-}" = "sh" ] || [ "${1:-}" = "bash" ]; then exec "$@"; fi
if [ "${1:-}" = "--version" ]; then exec "$APP/antchonk" --version; fi

MODEL_PATH="${MODEL_PATH:-}"
if [ -z "$MODEL_PATH" ]; then
  echo "antchonk-linux-nvidia: set MODEL_PATH to your NemoChonk GGUF (or mount the folder at /models)" >&2
  exit 1
fi
if [ -d "$MODEL_PATH" ]; then
  MODEL=$(find "$MODEL_PATH" -maxdepth 2 -type f -name '*.gguf' \
            ! -name 'mmproj*' ! -name '*mtp*' 2>/dev/null | sort | head -n 1 || true)
else
  MODEL="$MODEL_PATH"
fi
if [ ! -f "$MODEL" ]; then
  echo "antchonk-linux-nvidia: model file not found: $MODEL" >&2
  exit 1
fi

# Extract the Tekken v15 tokenizer folder from the GGUF header (no tekken.json needed).
TOKENIZER_DIR="$STATE/tokenizer"
if [ ! -f "$TOKENIZER_DIR/tokenizer.json" ]; then
  "$PY" -X utf8 -I -B "$APP/rtx/tokenizer_from_gguf.py" "$MODEL" "$TOKENIZER_DIR"
fi

PORT="${PORT:-8093}"
HOST="${HOST:-0.0.0.0}"
CONTEXT="${CONTEXT:-131072}"
KV="${KV:-bf16}"
TMAX="${TMAX:-64}"
SPEC="${SPEC:-1}"
VRAM_RESERVE_MIB="${VRAM_RESERVE_MIB:-512}"
DMTP5="${DMTP5:-}"
VISION="${VISION:-}"          # optional mmproj GGUF path for picture input
VISION_MODE="${VISION_MODE:-auto}"  # auto|gpu|demand|cpu (auto <= 22 GiB VRAM -> CPU vision)

# API key: required when listening on 0.0.0.0; set NO_API_KEY=1 to force loopback without a key.
API_ARGS="--no-api-key"
if [ "${NO_API_KEY:-0}" != "1" ]; then
  KEY="${API_KEY:-}"
  if [ -z "$KEY" ]; then
    KEY_FILE="$STATE/api-key"
    if [ -f "$KEY_FILE" ]; then
      KEY=$(cat "$KEY_FILE")
    else
      KEY=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
      printf '%s\n' "$KEY" > "$KEY_FILE"
      echo "antchonk-linux-nvidia: generated API key: $KEY"
    fi
  fi
  API_ARGS="--api-key $KEY"
fi

# Write the run config in the exact shape antchonk's start.ps1 uses for serve/server.py.
MODEL="$MODEL" CONTEXT="$CONTEXT" PORT="$PORT" KV="$KV" TMAX="$TMAX" \
SPEC="$SPEC" VRAM_RESERVE_MIB="$VRAM_RESERVE_MIB" DMTP5="$DMTP5" \
VISION="$VISION" VISION_MODE="$VISION_MODE" \
"$PY" -X utf8 -I -B -c '
import json, os
m = os.environ["MODEL"]
args = ["--model", m, "--ctx", os.environ["CONTEXT"], "--max-ctx", os.environ["CONTEXT"],
        "--kv", os.environ["KV"], "--tmax", os.environ["TMAX"],
        "--spec", os.environ["SPEC"], "--vram-reserve-mib", os.environ["VRAM_RESERVE_MIB"]]
if os.environ.get("DMTP5"):
    args += ["--dmtp5", os.environ["DMTP5"]]
if os.environ.get("VISION"):
    args += ["--vision", os.environ["VISION"], "--vision-mode", os.environ["VISION_MODE"]]
env = {
    "NCX_PROFILE": "/opt/antchonk/experts.profile",
    "NCX_RAM_KEEP_GIB": "4.5",
    "NCX_SCRATCH_MAX": "16",
    "NCX_PP_STAGE": "128,512",
    "NCX_PP_LM_MAX": "32768",
    "NCX_PP_FRAC": "0.92",
    "NCX_PP_LM_FRAC": "0.92",
    "NCX_SPEC_SAMPLED": "1",
    "NCX_KV_MARGIN_MIB": "256",
}
# Allow any NCX_* container env var to override the defaults above (e.g. NCX_RAM_KEEP_GIB=2.0).
for k, v in os.environ.items():
    if k.startswith("NCX_"):
        env[k] = v
cfg = {
    "arch": "nemochonk", "family": "nemochonk", "backend": "cuda",
    "exe": "/opt/antchonk/antchonk", "cwd": "/opt/antchonk",
    "log": "/data/state/engine.log", "model": m,
    "tokenizer": "/data/state/tokenizer",
    "host": "127.0.0.1", "port": int(os.environ["PORT"]),
    "ctx": int(os.environ["CONTEXT"]), "max_tokens": 64000,
    "env": env, "args": args,
    "server": {
        "model_name": "nemochonk-nano-95b-a7b",
        "open_browser": False, "keep_past_reasoning": True,
        "reasoning_soft_landing": True, "answer_room": True,
    },
}
open("/data/state/run.json", "w", encoding="utf-8").write(json.dumps(cfg, indent=2))
'

echo "antchonk-linux-nvidia: model=$(basename "$MODEL") ctx=$CONTEXT kv=$KV port=$PORT host=$HOST"
# shellcheck disable=SC2086
exec "$PY" -X utf8 -I -B "$TERMINAL/serve/server.py" \
  --engine strata --config "$STATE/run.json" \
  --host "$HOST" --port "$PORT" --offline $API_ARGS
