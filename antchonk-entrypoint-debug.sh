#!/bin/sh
# Debug/passthrough entrypoint for antchonk-linux-nvidia (no image rebuild needed).
# Mount it into the container at a SEPARATE path and select it with --entrypoint:
#   -v /data/antchonk-entrypoint-debug.sh:/opt/antchonk/debug-entrypoint.sh:ro
#   --entrypoint /opt/antchonk/debug-entrypoint.sh
# Extra env (all optional):
#   EXTRA_ENGINE_ARGS   appended verbatim to the engine args, e.g. "--vision /models/.../Vision.strata --vision-mode cpu"
#   ENGINE_ARGS_JSON    full JSON array override of engine args (ignores EXTRA_ENGINE_ARGS)
#   PRINT_RUN_JSON      1: print /data/state/run.json before starting the server
set -eu
APP=/opt/antchonk
TERMINAL=/opt/strata/terminal
PY="$TERMINAL/python/bin/python3"
STATE=/data/state
mkdir -p "$STATE"

clean_val() {
  v=${1%%#*}
  while [ -n "$v" ] && [ "${v%[![:space:]]}" = "$v" ]; do v=${v%?}; done
  printf '%s' "$v"
}
MODEL_PATH=$(clean_val "${MODEL_PATH:-}")
if [ -z "$MODEL_PATH" ]; then echo "set MODEL_PATH" >&2; exit 1; fi
if [ -d "$MODEL_PATH" ]; then
  MODEL=$(find "$MODEL_PATH" -maxdepth 2 -type f -name '*.gguf' ! -name 'mmproj*' ! -name '*mtp*' | sort | head -n1 || true)
else MODEL="$MODEL_PATH"; fi
[ -f "$MODEL" ] || { echo "model not found: $MODEL" >&2; exit 1; }

TOKENIZER_DIR="$STATE/tokenizer"
if [ ! -f "$TOKENIZER_DIR/tokenizer.json" ]; then
  "$PY" -X utf8 -I -B "$APP/rtx/tokenizer_from_gguf.py" "$MODEL" "$TOKENIZER_DIR"
fi
cp -f "$TERMINAL/data/nemochonk-chat_template.jinja" "$TOKENIZER_DIR/chat_template.jinja"

PORT=$(clean_val "${PORT:-8093}")
HOST=$(clean_val "${HOST:-0.0.0.0}")
CONTEXT=$(clean_val "${CONTEXT:-131072}")
KV=$(clean_val "${KV:-bf16}")

MODEL="$MODEL" CONTEXT="$CONTEXT" PORT="$PORT" KV="$KV" \
"$PY" -X utf8 -I -B -c '
import json, os, shlex
m = os.environ["MODEL"]
args = ["--model", m, "--ctx", os.environ["CONTEXT"], "--max-ctx", os.environ["CONTEXT"],
        "--kv", os.environ["KV"], "--tmax", "64", "--spec", "1", "--vram-reserve-mib", "512"]
override = os.environ.get("ENGINE_ARGS_JSON")
if override:
    args = json.loads(override)
else:
    vision = os.environ.get("VISION", "").split("#", 1)[0].strip()
    if vision:
        vm = os.environ.get("VISION_MODE", "auto").split("#", 1)[0].strip()
        args += ["--vision", vision, "--vision-mode", vm]
    if os.environ.get("EXTRA_ENGINE_ARGS"):
        args += shlex.split(os.environ["EXTRA_ENGINE_ARGS"])
env = {"NCX_PROFILE": "/opt/antchonk/experts.profile"}
for k, v in os.environ.items():
    if k.startswith("NCX_"):
        env[k] = v.split("#", 1)[0].strip()
cfg = {"arch": "nemochonk", "family": "nemochonk", "backend": "cuda",
       "exe": "/opt/antchonk/strata-nemochonk", "cwd": "/opt/antchonk",
       "log": "/data/state/engine.log", "model": m,
       "tokenizer": "/data/state/tokenizer",
       "host": "127.0.0.1", "port": int(os.environ["PORT"]),
       "ctx": int(os.environ["CONTEXT"]), "max_tokens": 64000,
       "env": env, "args": args,
       "server": {"model_name": "nemochonk-nano-95b-a7b", "open_browser": False,
                  "keep_past_reasoning": True, "reasoning_soft_landing": True}}
# Upstream v0.2.47 nemochonk_kind._pack_keys() derives --vision/--vision-mode from these
# keys and DROPS raw flags unless they are in user_args. Set both keys so vision survives.
vision = next((args[i + 1] for i in range(len(args) - 1) if args[i] == "--vision"), "")
vmode = next((args[i + 1] for i in range(len(args) - 1) if args[i] == "--vision-mode"), "cpu")
if vision:
    cfg["nemochonk_vision"] = vision
    cfg["nemochonk_vision_device"] = vmode
drafter = next((args[i + 1] for i in range(len(args) - 1) if args[i] == "--dmtp5"), "")
if drafter:
    cfg["nemochonk_dmtp5"] = drafter
open("/data/state/run.json", "w", encoding="utf-8").write(json.dumps(cfg, indent=2))
print("debug engine args:", " ".join(args), flush=True)
'
[ "${PRINT_RUN_JSON:-0}" = "1" ] && cat "$STATE/run.json"

API_ARGS="--no-api-key"
if [ "$(clean_val "${NO_API_KEY:-0}")" != "1" ]; then
  KEY=$(clean_val "${API_KEY:-}")
  if [ -z "$KEY" ]; then
    KEY_FILE="$STATE/api-key"
    if [ -f "$KEY_FILE" ]; then KEY=$(cat "$KEY_FILE"); else
      KEY=$(head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n')
      printf '%s\n' "$KEY" > "$KEY_FILE"
      echo "generated API key: $KEY"
    fi
  fi
  API_ARGS="--api-key $KEY"
fi
# shellcheck disable=SC2086
exec "$PY" -X utf8 -I -B "$TERMINAL/serve/server.py" \
  --engine strata --config "$STATE/run.json" \
  --host "$HOST" --port "$PORT" --offline $API_ARGS
