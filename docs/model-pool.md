# Automatic VRAM Management & On-Demand Models

AI Station manages GPU VRAM and RAM parking transparently in the background. You do not need to enable or configure a separate model pool mode.

## Transparent desktop behavior

1. **Presets first:** Open **Overview** to preview, tune and start GPU presets (`Auto`, `Fastest`, `Multi Agent`, `Cybersecurity`, `Creative Writing`).
2. **On-demand OpenAI API:** Apps connect to the station's OpenAI URL (default `http://127.0.0.1:8003/v1`) and request any installed catalog ID or local GGUF ID from `GET /v1/models` (or the active engine's API ID / `-subagent` alias). Discovery loads no weights. Names of replaced models lead to their successor. A `404` names the reason in its message: `model_not_ready` stands for a known model that still needs a download, a newer engine or a conversion, `model_not_found` for an unknown name.
3. **Automatic GPU placement & RAM parking:** On each load, AI Station checks compatible GPUs (preferring your selected GPU when started from Overview/Models, or descending free VRAM for API requests, then supported two-GPU NVIDIA splits). When VRAM is needed, idle models are **parked in RAM** rather than cold-unloaded so they reload quickly on the next request. Active requests and streams are never interrupted.
4. **Compact residency controls:** When models are loaded or parked in RAM, **Overview** shows a compact **Active & parked models** strip with one-click **Park**, **Load**, and **Free RAM** actions, and **Models** displays live `Running` / `In RAM` badges.
5. **Pure Telemetry:** **Telemetry** stays focused on live performance charts, GPU/system sensors, KV cache, slots, requests, and logs. When two or more models are loaded simultaneously across GPUs, a compact switcher in the telemetry bar lets you inspect each worker.
6. **Memory settings:** Configure **Idle Park to RAM (minutes)**, **RAM Parking Limit (GiB, 0 = Auto half of system RAM with 8 GiB headroom)**, and **Extra VRAM Reserve per GPU (MiB)** in **Settings → Model & Engine → Hardware, GPU & Memory Tuning**. Changes take effect immediately.

## Automatic routing

The automatic pool appends six virtual IDs to model discovery. Use them on chat, completion and Responses requests. Exact IDs, manual profiles, embedding requests and lifecycle controls keep their existing behavior.

| ID | Policy |
|---|---|
| `station/auto` | Select a workload from content parts, tools, reasoning options and simple English or German keywords |
| `station/fast` | Estimate latency from load time, first token, output limit and decode throughput |
| `station/coding` | Prefer the code-tracing check, tool calls and coding-oriented models |
| `station/reasoning` | Favor the ordering puzzle check and reasoning families, skip models with reasoning disabled |
| `station/subagent` | Favor spare slots and measured parallel throughput, use a configured helper context when available |
| `station/vision` | Require an enabled vision worker. Enable Vision on a compatible installed model first |

Image parts require vision even under another virtual ID. Input length is an estimate based on text bytes, tool definitions and a per-image allowance. The router checks context again after placement. Each engine remains responsible for tokenizer limits and supported request fields. The small synthetic checks are signals for ranking. They cannot establish general coding or reasoning quality.

```sh
curl http://127.0.0.1:8003/v1/chat/completions -i \
  -H 'Content-Type: application/json' -H 'X-Station-Session: editor-42' \
  -d '{"model":"station/auto","messages":[{"role":"user","content":"Explain this Python expression: range(3)"}]}'
```

With a configured API key, supply the usual Bearer header. The response header `X-Station-Model` identifies the selected route. Pool events show the workload and GPU assignment. The body and stream come from the engine. Supply a stable `X-Station-Session` per conversation for affinity. Otherwise the router uses `prompt_cache_key` or the first user text. Up to 512 hashes are kept in memory for 30 minutes per pool, scoped to the virtual ID. Affinity is best effort. Use an exact model for engine-local state such as a prior response ID.

The router ranks installed candidates by recent benchmark evidence, compatible GPUs, memory, GPU utilization, queue depth, available slots, residency and prior load times. The placement planner still checks current capacity. With no measurements, hardware and catalog estimates apply. Run **Optimize** after changing model settings or engines. The router can try up to three candidates on admission failures, failed connections or upstream 5xx before response headers. A failed idle worker can be stopped and reloaded on demand. Failed candidates lose priority for 30 seconds. Client errors and streams that have started are never replayed.

### Profiles and priorities

Open **Settings → API & Agents → Automatic model routing** while automatic placement is active. Pick a virtual ID and up to three installed models in order, then click **Save profile now**. Changes apply to new requests and clear session affinity. **Reset profile** restores automatic selection for that ID. A restricted profile requires at least one model. For example, the following settings let coding requests use only the two listed models. Replace the example IDs with installed IDs from `GET /v1/models`.

```json
{
  "routing_profiles": {
    "station/coding": {
      "models": ["my-coder", "my-backup"],
      "fallback": false,
      "priority": "high"
    }
  }
}
```

Compatibility checks apply first. A recent failure can demote a preferred model, and a healthy session match takes precedence over model order. With fallback enabled, other compatible models can fill unused places in the three-candidate shortlist. With fallback disabled, the router stays within the list even when none can serve the request.

In the automatic pool, waiting requests compete for a free worker slot or the next model load. Requests for independent running workers can proceed in parallel. Priority defaults to `normal` for main requests and `background` for `station/subagent` and direct helper aliases. Assign `high` to favor an interactive profile. The queue is FIFO within each priority and promotes waiters one level every 15 seconds. Active streams and model loads finish uninterrupted. Manual pools keep engine-managed concurrency.

Keep the HTTP connection open until the response arrives. The pool removes disconnected clients from the queue and treats a TCP write-side close as a disconnect. If a model load has already started, it can finish and serve the next request. A second dashboard model switch during a load returns an error and preserves the current selection.

### GPU assignment

All six profiles start in **Auto**. Existing settings keep their model order, fallback and priority. Clients continue to send the same virtual IDs. No benchmark or profile edit is required.

- With one GPU, all profiles share it. With several, Auto prefers discrete cards. The five main profiles target the GPU with the most VRAM, preferring a GPU without an active display on ties. `station/subagent` prefers a secondary GPU without an active display when possible. This target stays stable across fluctuations in free memory.
- A running model stays where it is. For a new load, Auto considers backend compatibility, benchmark failures, estimated memory needs including the reserve, active requests and GPU utilization. A suitable idle GPU can take over when the target is busy or short on memory. The planner verifies current capacity at launch and can use supported splits.
- To require one device, select a profile under **Settings → API & Agents → Automatic model routing**, change **GPU assignment**, then click **Save profile now**. Every fallback model must use that GPU alone. An existing worker on another GPU can move after active requests finish. If the device is missing or no worker can load there, the request fails. Choose **Auto** and save to remove just the pin. **Reset profile** clears all preferences for that ID.

For example, with a 32 GiB RTX 5090 and a 12 GiB RTX 3080 Ti, Auto targets the 5090 for coding and the 3080 Ti for helpers. It can still serve a helper on the 5090 if its weights or context will not fit on the 3080 Ti.

`GET /v1/capabilities` lists `gpus` and each virtual profile's `placement` with `mode`, `target` (GPU index or null) and `reason`. For manual configuration use the opaque `id` from `gpus` as the profile's `gpu` value. Omit the field or set it to `"auto"` for automatic placement. NVIDIA device IDs follow the GPU UUID across index changes. Other backends use vendor, name and index, so check the selection after hardware changes. Under **Telemetry → Routing decisions & queue** or in `GET /v1/routing`, compare `placement.target` with the actual `gpus` and inspect the candidate reasons.

### Desktop memory and shared helper slots

The client or orchestrator chooses when to start a subagent. Send its separate request to `station/subagent`. A worker with multiple slots can run both requests concurrently. A busy single slot can serve them sequentially. Every request needs its own context. The router checks the helper context limit, main-first reservation, queue and free slots before preferring a compatible running worker. Profile restrictions and manual GPU pins still apply.

For new loads, the automatic pool accounts for current VRAM usage, the configured reserve and an additional 1,024 MiB per GPU with an active display. Display telemetry comes from NVIDIA drivers, Windows DXGI or Linux DRM connectors when available. Unknown status leaves the standard reserve in place. The budget is checked again during placement. When a large engine was just unloaded, the next load first waits until the operating system has returned its RAM and VRAM, for up to three minutes on Windows. The pool events in **Telemetry** show waits of more than one second. Before Basalt loads a model with experts in RAM, the pool releases parked weights until that model fits. If other programs still occupy the RAM, an event warns that Basalt will read experts from SSD. It does not impose a hard OS memory limit or evict an active worker when desktop usage changes.

If the usual helper would need a different GPU, Auto can first try a smaller permitted model that fits the target. A model that failed the local Agent or Quality suite does not qualify. If the profile lists preferred models, an untested alternative does not qualify either and stays a last resort. Run **Optimize → Agent** or **Quality** to qualify a small model. It estimates required memory from the catalog VRAM floor or local GGUF weight bytes plus 512 MiB. For Qwen4 ISTA GGUF on NVIDIA, a tight budget also triggers a check of the requested context and CPU expert offload before dropping the preferred model. The engine plan determines whether a model actually fits. Placement uses the ISTA memory requirement in MiB to avoid rejecting a fit because the displayed GiB value rounds up. To limit quality trade-offs, select trusted helper models and **Only listed models**. Model fallback never changes a manual GPU pin.

Use `GET /v1/capabilities` to check `gpus[].display_active`, `gpus[].desktop_reserve_mib`, `models[].free_slots` and `models[].free_helper_slots`. Slot counts are snapshots. The scheduler checks availability again before admission.

See [adaptive routing](adaptive-routing.md) for automatic slot and context sizing, agent qualifications, LocalBench imports, and optional inference peers.

### Discovery and diagnostics

```sh
curl http://127.0.0.1:8003/v1/capabilities
curl http://127.0.0.1:8003/v1/routing
```

Use the same authorization as for model discovery. Neither request loads weights.

- `/v1/capabilities` returns `models` with context, slots, state, vision, reasoning, tool-call evidence and optional quality results. Check `live` to distinguish an active worker from configured limits. A `null` tools result means there is no scored observation. Check `benchmark_build` and `benchmark_gpu` before comparing measurements. The `virtual` array reports each profile and aggregate capabilities. Its context is the largest candidate limit. Actual placement depends on available memory and the request.
- `/v1/routing` returns the pending `queue` (priority 0, 1 or 2 for background, normal or high) and the latest 200 virtual routing attempts, newest first. **Telemetry → Routing decisions & queue** shows the shortlist, ranking factors, estimated cost, selected model, actual GPUs and outcome. Each fallback attempt gets its own entry. The in-memory history excludes prompts, outputs and session keys and resets with the pool.

Select **Quality** under **Optimize** to run 12 extra synthetic checks at the 4K benchmark setting. Full runs include them in each 4K trial. A group needs at least two scored results to influence ranking. Incomplete probes are unscored. Existing history works without the new scores.

With client registration enabled, the automatic pool adds all six virtual IDs to the selected OpenCode and Pi configurations. T3 Code uses these adapters. The T3 Code selection updates an existing Pi installation. Select Pi explicitly to create its configuration. Reload clients that cache their model list.

## GPU and engine support

Different workers can run concurrently on different vendors. A single model can span two GPUs only on supported NVIDIA splits. The same RAM budget and idle parking rules apply across all vendors.

| GPU | Installed backends used automatically |
|---|---|
| NVIDIA | CUDA llama.cpp, Basalt, Strata CUDA, and q27 (Qwen3.8) |
| AMD | Vulkan or ROCm llama.cpp, Strata HIP on supported Radeon cards |
| Intel | Vulkan llama.cpp with measured VRAM and a matching engine device |

Use **Models** to install the appropriate engine and weights. AMD llama.cpp tries Vulkan first unless ROCm is preferred, then checks the other runtime if planning fails. Non-ISTA Qwen4 llama.cpp profiles, Basalt and q27 remain NVIDIA CUDA-only. Betta's Basalt pack requires NVIDIA Blackwell.

CUDA workers use NVIDIA UUIDs. Vulkan and ROCm require a unique matching device from the engine's device list. If names are ambiguous or free VRAM cannot be measured, placement fails instead of assigning the wrong GPU. With one Radeon card that Strata supports, Strata finds it itself and skips the integrated graphics of a Ryzen. With several, AI Station asks Strata for its device list and needs a unique match there too, so two cards of the same model do not work. A mixed NVIDIA and AMD host can run both engines independently.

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
