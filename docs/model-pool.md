# Automatic VRAM Management & On-Demand Models

AI Station manages GPU VRAM and RAM parking transparently in the background. You do not need to enable or configure a separate model pool mode.

## Transparent desktop behavior

1. **Presets first:** Open **Overview** to preview, tune and start GPU presets (`Auto`, `Fastest`, `Multi Agent`, `Cybersecurity`, `Creative Writing`).
2. **On-demand OpenAI API:** Apps connect to the station's OpenAI URL (default `http://127.0.0.1:8003/v1`) and request any installed catalog ID or local GGUF ID from `GET /v1/models` (or the active engine's API ID / `-subagent` alias). Discovery loads no weights.
3. **Automatic GPU placement & RAM parking:** On each load, AI Station checks compatible GPUs (preferring your selected GPU when started from Overview/Models, or descending free VRAM for API requests, then supported two-GPU NVIDIA splits). When VRAM is needed, idle models are **parked in RAM** rather than cold-unloaded so they reload quickly on the next request. Active requests and streams are never interrupted.
4. **Compact residency controls:** When models are loaded or parked in RAM, **Overview** shows a compact **Active & parked models** strip with one-click **Park**, **Load**, and **Free RAM** actions, and **Models** displays live `Running` / `In RAM` badges.
5. **Pure Telemetry:** **Telemetry** stays focused on live performance charts, GPU/system sensors, KV cache, slots, requests, and logs. When two or more models are loaded simultaneously across GPUs, a compact switcher in the telemetry bar lets you inspect each worker.
6. **Memory settings:** Configure **Idle Park to RAM (minutes)**, **RAM Parking Limit (GiB, 0 = Auto half of system RAM with 8 GiB headroom)**, and **Extra VRAM Reserve per GPU (MiB)** in **Settings → Model & Engine → Hardware, GPU & Memory Tuning**. Changes take effect immediately.

## GPU and engine support

Different workers can run concurrently on different vendors. A single model can span two GPUs only on supported NVIDIA splits. The same RAM budget and idle parking rules apply across all vendors.

| GPU | Installed backends used automatically |
|---|---|
| NVIDIA | CUDA llama.cpp, Basalt, Strata CUDA, and q27 (Qwen3.8) |
| AMD | Vulkan or ROCm llama.cpp, Strata HIP on supported Radeon cards |
| Intel | Vulkan llama.cpp with measured VRAM and a matching engine device |

Use **Models** to install the appropriate engine and weights. AMD llama.cpp tries Vulkan first unless ROCm is preferred, then checks the other runtime if planning fails. Non-ISTA Qwen4 llama.cpp profiles, Basalt and q27 remain NVIDIA CUDA-only. Betta's Basalt pack requires NVIDIA Blackwell.

CUDA workers use NVIDIA UUIDs. Vulkan and ROCm require a unique matching device from the engine's device list. If names are ambiguous or free VRAM cannot be measured, placement fails instead of assigning the wrong GPU. Strata HIP currently requires a single AMD adapter. A mixed NVIDIA and AMD host can run both engines independently.

## Headless & manual profiles (CLI)

For headless servers, run:

```sh
python run-station.py --model-pool auto
```

Or pass a custom JSON profile for explicit aliases, fixed GPU placements, or a restricted model list:

```sh
python run-station.py --model-pool pool.json --api-port 8003
```

```json
{
  "ram_gib": 96,
  "reserve_mib": 512,
  "dynamic": true,
  "idle_minutes": 0,
  "models": {
    "main": {
      "model": "qwen4-basalt-nvidia-nvfp4",
      "gpus": [0],
      "ram": true
    },
    "helper": {
      "model": "gemma4-e4b-q8-12g",
      "tuning": {"context_size": 32768, "slots": 2},
      "gpus": [1],
      "ram": true
    },
    "shared": {
      "model": "gemma4-31b-q4xl-32g",
      "gpus": [0, 1],
      "ram": true
    }
  }
}
```

- `dynamic: true` allows spare-VRAM sharing, automatic RAM parking, and LRU eviction across GPUs in the profile.
- `ram_gib` limits locked weight files in RAM (`0` in dynamic/automatic mode uses half of system RAM while keeping 8 GiB OS headroom). Oldest parked entries are released first under pressure.
- `reserve_mib` keeps extra headroom per GPU (default `512`, minimum `256`).
- `idle_minutes` (0–1440) optionally parks idle workers from VRAM into RAM after N minutes of inactivity (`0` = park only when VRAM is needed).

## OpenAI & Control Endpoints

| Endpoint | Behavior |
|---|---|
| `GET`/`HEAD /v1/models`, `/models` | List installed model IDs (or manual aliases) with OpenAI + llama.cpp metadata (`created`, `status`, `context_length`, `meta.n_ctx`) without loading weights; running models appear first |
| `GET`/`HEAD /v1/models/{id}`, `/models/{id}` | Retrieve a single model card by exact ID (including URL-encoded `local:...`) or API alias |
| `GET`/`HEAD /health`, `/v1/health` | Health status and list of currently loaded models |
| `POST /v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/embeddings` (and `/chat/completions`, `/completions`, `/responses`, `/embeddings`) | Load/restore requested model on demand (or route to the sole loaded worker if `model` is omitted) and stream or return completion |
| `POST /completion`, `GET /props`, `GET`/`POST /slots`, `POST /tokenize`, `POST /detokenize` | llama.cpp-compatible endpoints for clients such as SillyTavern (`/props`, `/slots`, `/tokenize`, `/detokenize` query the loaded worker without triggering cold loads) |
| `GET /pool/status` | Inspect device assignments, active requests, locked RAM bytes, and warnings |
| `POST /pool/load` | Preload a model with `{"model":"..."}` |
| `POST /pool/unload` | Park an idle model in RAM with `{"model":"..."}` or release RAM too with `{"model":"...","cold":true}` |
