# antchonk-linux-nvidia

Docker image for [antchonk](https://github.com/Makdok/antchonk) (`ncx`, the fast GSQ-RCO / C2-Lite CUDA engine for Mistral 5 NemoChonk Nano 95B-A7B) on **Linux + NVIDIA RTX 30-series (`sm_86`)**.

## How compilation time is reduced

- **Runtime base is upstream's prebuilt image** `ghcr.io/niko1221/strata:0.2.47-cuda13` — it already carries the Python 3.12 Terminal (`serve/server.py`, `nemochonk_tokenizer`, `gguf_reader`) and the CUDA 13 runtime libraries. No upstream code is compiled here.
- **Builder compiles only antchonk's `ncx` target** for one architecture (`-DCMAKE_CUDA_ARCHITECTURES=86`), shallow-fetched at pinned `c9923d96a4a44626e8daad0a3352f8851f4bff6d` (0.3.1), with `ccache` + GitHub Actions `gha` and registry `buildcache` layers.
- The binary is installed as `/opt/antchonk/strata-nemochonk` so upstream `serve/nemochonk_kind.py` (`EXE_PREFIX = "strata-nemochonk"`) recognises it as a NemoChonk engine — enabling the full NemoChonk dialect, tool-call parsing and in-process CPU vision.

## Run with your existing GGUF

No model conversion, no extra model download. Mount your ISTA-DASLab or Abiray GGUF and point `MODEL_PATH` at it:

```sh
docker run -d --name antchonk --gpus all \
  -p 127.0.0.1:8093:8093 \
  --ulimit memlock=-1:-1 --shm-size 2g --stop-timeout 120 \
  -v /path/to/models:/models:ro -v antchonk-data:/data \
  -e MODEL_PATH=/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GSQ-RCO-GGUF-IQ2_S.gguf \
  ghcr.io/yakuza8702/antchonk-linux-nvidia:sm86
```

OpenAI-compatible endpoint: `http://127.0.0.1:8093/v1` (model id `nemochonk-nano-95b-a7b`; API key printed on first start or set `API_KEY`).

Host requirements: NVIDIA driver **580+**, NVIDIA Container Toolkit, ~41 GB free RAM for `IQ2_S` (34 GB), 12 GB VRAM on RTX 3060.

### Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_PATH` | (required) | Full path to your GGUF, or its folder |
| `CONTEXT` | `131072` | Context tokens (`262144` for 256K) |
| `KV` | `bf16` | KV cache format |
| `PORT` | `8093` | HTTP port |
| `HOST` | `0.0.0.0` | Bind address (set `127.0.0.1` for local-only) |
| `API_KEY` | auto-generated | API key; use `NO_API_KEY=1` for loopback without a key |
| `VRAM_RESERVE_MIB` | `512` | VRAM left free for other programs |
| `DMTP5` | empty | Optional path to a DMTP-5 `.strata` pack, or `gguf` if your GGUF embeds the MTP block |
| `VISION` | empty | Optional path to `mmproj-*.gguf` for picture input |
| `VISION_MODE` | `auto` | `auto` (GPU on-demand on <22 GiB VRAM), `cpu`, `demand`, `gpu` |
| `CONVERSATION_CACHE_MIB` | `0` (off) | Host-RAM session parking: e.g. `2048` lets switching away and back to a long chat resume from cache instead of cold prefill |
| `CONVERSATION_CACHE_SLOTS` | `2` | Number of parked conversations |
| `CONVERSATION_CACHE_MIN_TOKENS` | `1024` | Minimum tokens before a conversation is parked |
| `DISABLE_TOOLS` | `0` | `1` strips `tools` from prompt rendering so the model never sees harness tool definitions / `<tool_call>` examples |
| `USE_GGUF_TEMPLATE` | `0` | `1` uses the GGUF's embedded chat template instead of the pinned Mistral-common template (matches polystrata) |
| `ANSWER_ROOM` | `1` | `0` lets long thinking consume `max_tokens` instead of reserving ~¼ for the answer |
| `REASONING_SOFT_LANDING` | `1` | `0` cuts thinking at the budget mid-sentence instead of inserting a landing note and waiting for a sentence end |
| `API_MONITOR` | `1` | `0` disables `/api/requests` (needed by the standalone Monitor page's live stats) |
| `POLY_TOOL_FORMAT` | `0` | `1` uses the GGUF's embedded template with OpenAI-wrapped tool dicts (no `canonical_tools` / `native_json_schema` rewrite), keeping tool calling while matching polystrata's prompt format |
| `DISABLE_WEB_CHAT` | `0` | `1` serves the standalone Monitor page at `/` instead of the chat UI (no Chat tab; stats/request inspector and all API routes still work) |

## Build

`.github/workflows/build.yml` builds and pushes `ghcr.io/yakuza8702/antchonk-linux-nvidia:sm86` and `:latest`.
