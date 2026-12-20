# On-demand GPU model pool

Each project uses the same OpenAI base URL and sends a different `model`. The pool runs inside AI Station or as a separate headless process.

## Automatic mode

Install models and their engines in **Models**. Open **Model pool**, stop any running single model, select **Automatically serve all supported GPU models** and choose **Save & start pool**. Automatic mode is preselected for new pools. Select **Start the pool instead of a single model** to keep using it on startup. Existing profiles keep their current behavior. Turning automatic mode off restores the saved manual rows.

For headless use, run `python run-station.py --model-pool auto` or use `{"automatic": true}` as the JSON profile. No GPU list, model rows or RAM budget are required.

1. Request `GET /v1/models` for installed, pool-supported catalog IDs and local GGUF IDs. Discovery loads no weights. The desktop refreshes the list on setup completion and library scans. Restart a headless pool to rescan.
2. Send the exact ID as `model` in a normal OpenAI request. An engine API name also works when unique or when it matches the station's selected variant. Use exact IDs to disambiguate variants. Manual aliases are inactive in automatic mode. Unknown names never trigger downloads.
3. On each load the pool tries GPUs in descending order of free VRAM, then supported two-GPU NVIDIA splits. The launch planner checks hardware compatibility, context and free memory at request time. If necessary the pool parks the least recently used idle worker on an eligible GPU and measures again. Active requests and streams retain their workers.
4. **Overview** shows resident and parked models. **Manage pool** lists all available IDs. Automatic models inherit saved tuning. The default RAM limit is half of system RAM with 8 GiB headroom. **Memory limits and idle timeout** lets you adjust the defaults. Parking retains weight files only. A reload rebuilds the KV cache and may fall back to disk.

With LAN sharing enabled, every authorized client can request every discovered model, including local GGUFs. Use manual mode for a restricted list.

## GPU and engine support

Different workers can run concurrently on different vendors. A single model can span two GPUs only on supported NVIDIA splits. The pool uses the same RAM budget and idle rules for all vendors.

| GPU | Installed backends the pool can use |
|---|---|
| NVIDIA | CUDA llama.cpp, supported Basalt models and Strata CUDA |
| AMD | Vulkan or ROCm llama.cpp, Strata HIP on supported Radeon cards |
| Intel | Vulkan llama.cpp with measured VRAM and a matching engine device |

Use **Setup** in Models to install the appropriate engine. AMD llama.cpp tries Vulkan first unless ROCm is preferred, then checks the other runtime if planning fails. Non-ISTA Qwen4 llama.cpp profiles and Basalt remain CUDA-only. Betta's Basalt pack requires NVIDIA Blackwell. q27 remains available in single-model mode.

**GPUs & RAM** reports the selected device and runtime. The pool uses NVIDIA UUIDs for CUDA. For Vulkan and ROCm it requires a unique matching device from the engine's device list. If names are ambiguous or free VRAM cannot be measured, placement fails instead of assigning the wrong GPU. Strata HIP currently requires a single AMD adapter. A mixed NVIDIA and AMD host can run both engines independently. Check the station's GPU indices after hardware changes.

## Manual profiles

Clear **Automatically serve all supported GPU models** to manage individual routes.


1. Install the models in **Models**, then open **Model pool** or find it with Ctrl+K. Choose **Add model** for each additional project. Give each row a unique API name, such as `main` or `helper`.
2. Select a GPU for each row. Choose **Split** to use two GPUs for a supported model. The first GPU is the primary. Enable **Keep in RAM** on models you switch between frequently. The shared RAM limit appears when needed. **Memory limits and idle timeout** contains the extra VRAM reserve. The pool uses the same API URL as single-model mode.
3. **Save** keeps the setup for later. To switch modes now, stop any running single model, then choose **Save & start pool**. Copy the local URL into each project and use the API name from its row. The first request loads the model.
4. **Overview** shows which models are loaded, parked in RAM or available on demand. Use **Load**, **Park**, **Unload** and **Free RAM** to change residency manually. **Manage pool → Stop pool** returns to the editor and releases the workers and RAM locks. Wait for active requests before stopping.

Single-model mode remains the default. The optional startup checkbox makes the pool take precedence when AI Station starts. Clear it and save to restore the previous startup behavior. Exiting AI Station stops its pool. The desktop stores the profile beside its settings as `ai-station.pool.json`. On first use it can import `model-pool.json` from the configured storage directory. The original CLI file stays unchanged.

## Dynamic VRAM and RAM parking for manual profiles

Stop the pool, enable **Dynamic VRAM and RAM parking** in the editor and select **Save & start pool**. For headless use, set `"dynamic": true` next to `"models"`. Existing profiles keep exclusive GPU placement until enabled.

- A single GPU is a preference. The pool first checks current free VRAM there, then on other GPUs listed anywhere in this profile. Explicit two-GPU splits keep their exact devices and order. The pool can keep multiple workers on one GPU if the planner accepts the available space after reserves.
- If no placement fits, the pool checks which cards could run the model, releases the least recently used idle worker on a candidate placement and measures VRAM again. Active requests and streams keep their workers. Requests wait up to 120 seconds for busy workers. The pool cannot release allocations from other applications.
- All displaced models qualify for RAM parking and lock asynchronously in the background after the incoming worker is ready, while unchanged locks remain pinned across reloads within budget (evicting running models' pins first when space is tight). Set `ram_gib` to a maximum, or use 0 (also the default in dynamic mode) for half the system RAM. The pool releases older locks under memory pressure to keep 8 GiB available. If parking fails, the next request can still load from disk. Per-slot **Keep in RAM** choices remain saved for fixed mode.
- Optionally set `idle_minutes` from 1 to 1440 to park unused workers even without a competing request. The default 0 keeps them ready until space is needed. The pool checks idle time and RAM pressure every five seconds between launches.
- Send normal OpenAI requests with the slot alias. For example, alternating requests for `main` and `helper` automatically restore parked weights, restart the engine and rebuild its KV cache. No separate load request is required. Status and GPU-targeted unloads use each running worker’s actual placement.

## Slot tuning and telemetry

The API name identifies a model slot. Each slot can serve multiple parallel requests. Choose **Context · slots** in the editor or **Tune** on a running pool. **Profile** inherits the model’s saved setting at launch. **Auto** lets the engine choose the context. Choose a token level or enter a custom value between 8,192 and 1,048,576. Engine limits and auto-fit can reduce the effective context or parallelism.

By default, overrides affect only the selected slot. Two projects can use the same model with different contexts. Select **Also save these values in the model’s tuning profile** to make explicit values available to single-model mode and other slots that inherit the profile. In the editor, save or start the pool to commit the changes. Changing a loaded slot releases its idle worker. Other workers keep running and pick up inherited changes on their next launch.

From an installed model in **Models**, choose **Add to pool** to create a row, or **Assign to slot** to replace a model in a running pool. Confirm the target GPU before saving. To add or remove slots or change the shared RAM budget, stop the pool first.

- **Telemetry** brings all pool sections together on one page. Use the shortcuts at the top to jump between sections. **Model pool** shows placement, load time, active and waiting requests, routed requests, context and recent transitions. Select an API name for that worker’s charts, engine slots, requests and logs. After unloading, the last session stays available until the next launch, model replacement, reset or pool shutdown.
- **GPUs & RAM** shows usage across all applications, the launch estimate for each loaded model and the actual locked weight bytes for parked models. **Free RAM** releases the lock.

## Headless manual profiles

1. Install the engines and models through AI Station. Use `python run-station.py --list-models` for curated IDs and `python run-station.py --scan` for local GGUF IDs. Check GPU indices in AI Station.
2. Copy [model-pool.example.json](../model-pool.example.json) to `pool.json` and edit the routes. Use a RAM budget suitable for your machine. The example assumes a large host with an RTX 5090 at index 0 and a 3080 Ti at index 1.
3. Run `python run-station.py --model-pool pool.json --api-port 8003` from the checkout. Point clients to `http://127.0.0.1:8003/v1`. To reuse port 8003, first stop the existing inference server. Ctrl+C stops the pool and releases its workers and RAM locks. Restart to apply profile changes.

```json
{
  "ram_gib": 96,
  "reserve_mib": 512,
  "models": {
    "main": {
      "model": "qwen4-basalt-nvidia-nvfp4",
      "gpus": [
        0
      ],
      "ram": true
    },
    "helper": {
      "model": "gemma4-e4b-q8-12g",
      "tuning": {"context_size": 32768, "slots": 2},
      "gpus": [
        1
      ],
      "ram": true
    },
    "shared": {
      "model": "gemma4-31b-q4xl-32g",
      "gpus": [
        0,
        1
      ],
      "ram": true
    }
  }
}
```

- `main` uses GPU 0 exclusively. `helper` uses GPU 1 and can serve requests while `main` runs. The pool maps indices to NVIDIA UUIDs for each launch. Check indices again after hardware changes.
- `shared` takes both GPUs. Gemma and generic local GGUFs use a llama.cpp layer split weighted by available VRAM. Basalt MXFP8 and GLM use peer mode with the primary GPU first and hot experts on the peer. They still need a supported primary card. Single-card routes also support Basalt NVFP4, Inkling and CUDA llama.cpp Qwen4. Unsupported placements fail.
- In fixed mode, each GPU serves one pool model at a time. Multiple requests for the same model share the engine. A conflicting request waits up to 120 seconds for active requests, including streams, then returns HTTP 503 if still busy. The pool serializes starts and rechecks free VRAM after stopping idle conflicts. A failed switch can leave the prior model unloaded. Configure client timeouts to allow for engine startup.
- `reserve_mib` leaves extra room per GPU (default 512, minimum 256) in addition to the planner's headroom. Unknown capacity and insufficient VRAM block launch. Estimates and driver telemetry cannot prevent external processes from taking memory after admission. The pool uses per-model tuning, enforces auto-fit and ignores extra arguments, extra environment settings and engine idle timers.
- `ram: true` locks read-only mappings of the weight files when displaced or unloaded. The next launch can reuse the same physical pages through buffered or memory-mapped I/O. Basalt uses RAM placement for supported packs. The engine starts again and recreates its KV cache. This does not preserve conversations or guarantee zero disk I/O if the runtime uses direct reads. The pool never copies, rewrites or removes models.
- `ram_gib` limits parked files only. Allow additional RAM for running engines, context caches and other applications. The pool releases the oldest parked entry first and keeps 8 GiB of host headroom when locking. If a file exceeds the budget, available RAM is low, or the OS denies VirtualLock or mlock, the route goes cold with a warning. Linux users should check their locked memory limit. Unload with `cold: true` before replacing a locked file.

## Requests

The desktop pool and single-model mode share the API port (default 8003). Older pool profiles with a separate port automatically use the station API port. Change it in **Settings** and restart the active mode to apply it. The dashboard keeps its own port (default 8013). A separate headless process can still use `--api-port` to choose another port.

The pool follows AI Station's LAN setting (`127.0.0.1` by default, or the configured bind address when LAN sharing is enabled) while keeping internal worker engines bound strictly to loopback. It uses the configured Bearer API key if present. Send JSON with Content-Length from an API client. The pool forwards chat, completions, responses and embeddings when supported by the selected engine, including SSE streams. Responses identify the underlying engine model.

```sh
curl http://127.0.0.1:8003/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"helper","messages":[{"role":"user","content":"Say hello."}]}'
```

| Endpoint | Behavior |
|---|---|
| GET /v1/models | List automatic model IDs or manual aliases without loading weights |
| GET /pool/status | Inspect device assignments, active requests, locked bytes and warnings |
| POST /pool/load | Preload a route with `{"model":"main"}` |
| POST /pool/unload | Park an idle route with `{"model":"main"}` or release it completely with `{"model":"main","cold":true}` |
