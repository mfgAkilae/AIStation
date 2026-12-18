# On-demand CUDA model pool

Each project uses the same OpenAI base URL and sends a different `model`. The pool runs inside AI Station or as a separate headless process.

## Set up the pool in AI Station

1. Install the models in **Models**, then open **Model pool** or find it with Ctrl+K. Choose **Add model** for each additional project. Give each row a unique API name, such as `main` or `helper`.
2. Select a GPU for each row. Choose **Split** to use two GPUs for a supported model. The first GPU is the primary. Enable **Keep in RAM** on models you switch between frequently. The shared RAM limit appears when needed. **Advanced** contains the port and extra VRAM reserve.
3. **Save** keeps the setup for later. To switch modes now, stop any running single model, then choose **Save & start pool**. Copy the local URL into each project and use the API name from its row. The first request loads the model.
4. **Overview** shows which models are loaded, parked in RAM or available on demand. Use **Load**, **Park in RAM**, **Unload** and **Free RAM** to change residency manually. **Manage pool → Stop pool** returns to the editor and releases the workers and RAM locks. Wait for active requests before stopping.

Single-model mode remains the default. The optional startup checkbox makes the pool take precedence when AI Station starts. Clear it and save to restore the previous startup behavior. Exiting AI Station stops its pool. The desktop stores the profile beside its settings as `ai-station.pool.json`. On first use it can import `model-pool.json` from the configured storage directory. The original CLI file stays unchanged.

## Headless alternative

1. Install the engines and models through AI Station. Use `python run-station.py --list-models` for curated IDs and `python run-station.py --scan` for local GGUF IDs. Check GPU indices with `nvidia-smi -L`.
2. Copy [model-pool.example.json](../model-pool.example.json) to `pool.json` and edit the routes. Use a RAM budget suitable for your machine. The example assumes a large host with an RTX 5090 at index 0 and a 3080 Ti at index 1.
3. Run `python run-station.py --model-pool pool.json --api-port 8004` from the checkout. Point clients to `http://127.0.0.1:8004/v1`. To reuse port 8003, first stop the existing inference server. Ctrl+C stops the pool and releases its workers and RAM locks. Restart to apply profile changes.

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
- `shared` takes both GPUs. Gemma and generic local GGUFs use a llama.cpp layer split weighted by available VRAM. Basalt MXFP8 and GLM use peer mode with the primary GPU first and hot experts on the peer. They still need a supported primary card. Single-card routes also support Basalt NVFP4, Inkling and CUDA llama.cpp Qwen4. Unsupported placements fail. Strata, q27 and non-CUDA runtimes remain available in the normal station.
- Each GPU serves one pool model at a time. Multiple requests for the same model share the engine. A conflicting request waits up to 120 seconds for active requests, including streams, then returns HTTP 503 if still busy. The pool serializes starts and rechecks free VRAM after stopping idle conflicts. A failed switch can leave the prior model unloaded. Configure client timeouts to allow for engine startup.
- `reserve_mib` leaves extra room per GPU (default 512, minimum 256) in addition to the planner's headroom. Unknown capacity and insufficient VRAM block launch. Estimates and driver telemetry cannot prevent external processes from taking memory after admission. The pool uses per-model tuning, enforces auto-fit and ignores extra arguments, extra environment settings and engine idle timers.
- `ram: true` locks read-only mappings of the weight files when displaced or unloaded. The next launch can reuse the same physical pages through buffered or memory-mapped I/O. Basalt uses RAM placement for supported packs. The engine starts again and recreates its KV cache. This does not preserve conversations or guarantee zero disk I/O if the runtime uses direct reads. The pool never copies, rewrites or removes models.
- `ram_gib` limits parked files only. Allow additional RAM for running engines, context caches and other applications. The pool releases the oldest parked entry first and keeps 8 GiB of host headroom when locking. If a file exceeds the budget, available RAM is low, or the OS denies VirtualLock or mlock, the route goes cold with a warning. Linux users should check their locked memory limit. Unload with `cold: true` before replacing a locked file.

## Requests

The pool listens on loopback only, even when the desktop has LAN enabled. It uses the configured Bearer API key if present. Send JSON with Content-Length from a local API client. The pool forwards chat, completions, responses and embeddings when supported by the selected engine, including SSE streams. Responses identify the underlying engine model.

```sh
curl http://127.0.0.1:8004/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"helper","messages":[{"role":"user","content":"Say hello."}]}'
```

| Endpoint | Behavior |
|---|---|
| GET /v1/models | List project aliases without loading weights |
| GET /pool/status | Inspect device assignments, active requests, locked bytes and warnings |
| POST /pool/load | Preload a route with `{"model":"main"}` |
| POST /pool/unload | Park an idle route with `{"model":"main"}` or release it completely with `{"model":"main","cold":true}` |
