# Adaptive routing

## Use the local pool

Choose **Routing** for GPU and peer capacity, active virtual requests, pool queue, history and model qualifications. Expand a history row for up to three candidates, workload, ranking factors and placement. Costs are relative. Elapsed time includes admission and previous fallback attempts. The in-memory history holds 200 attempts and excludes prompts, answers, credentials and session IDs. It resets with the pool.

Use `station/auto` for chat or `station/subagent` for separate helper requests. The client starts each agent. Free slots in compatible workers can serve helpers. Model IDs still request individual models. See the [pool guide](model-pool.md) for preferences and pins.

English and German keywords in recent user text identify review, debugging, research, orchestration and small edits. The router combines matching agent tasks, imported category scores, transport reliability, estimated load time, context, speed, queue, desktop reserve and slot availability. Cost ranks candidates within placement, affinity and preference tiers. A poor overall agent qualification lowers priority for agent work. Failed connections and interrupted streams affect estimated reliability after at least three observations of the same model and role. HTTP success does not award quality points. When matching device results are missing, the router can reuse another setup’s task verdicts for the same model. It excludes the other setup’s timings and checks the engine build when known.

### Worker sizing

In automatic placement, virtual requests track concurrency and estimated context demand per model for ten minutes, up to 32 observations. The pool targets one slot for serial work, two for overlap and up to four at peak demand, subject to engine limits. For parallel demand it rounds estimated context up to a power of two with an 8K minimum. Serial demand returns to the engine's auto context. Saved settings are unchanged. Explicit per-model slot overrides, non-default effective slot counts and main-first workers retain their tuning. A specified context is preserved.

The next suitable request can resize an idle worker. A request that needs a larger context waits for active requests to finish, even if the worker has a free slot. A two-minute cooldown limits reloads unless a larger context is needed. The planner retries original tuning if the parallel plan cannot fit. Recent use favors keeping a worker resident. RAM parking and desktop-aware placement still use the configured memory budgets.

## Benchmark-based autotuning

With the automatic pool active, open **Optimize**, choose the GPU and installed models, select **Autotune** and start the benchmark. **Measured tuning profiles** shows the best validated launches and trial details. The checkbox controls idle trials and application of saved profiles for this pool session. Disabling it cancels tuning and leaves running workers alone.

Idle tuning is on by default. It considers newly discovered models, previously measured models after a build change and single-GPU residents without matching results. It waits at least three minutes after pool startup or model discovery, checks for active or queued work, recent use and GPU utilization above 20%, and runs one model at a time. A new request signals cancellation. Allow time for an engine load or non-streaming request to finish. A trial unloads the idle target model. AI Station loads it again afterwards, using a new profile if one fits its last workload. After an interruption the waiting request decides what loads, and the next idle run continues with the finished trials while the pool stays open. Other resident models stay in place.

Each run starts with the normal planner. It varies supported settings around that baseline, skipping duplicate launches and plans that cannot fit. This bounded search does not test every combination.

- The planner considers 1, 2, 4 and 8 slots and 8K, 32K, 128K, 512K and 1M context within engine and model limits.
- It compares engine-specific KV formats and default drafting against disabled speculation. On compatible llama.cpp builds it also tries smaller batches and microbatches, more CPU offload and reasoning budgets of 256 and 1024 tokens.
- Explicit model settings and desktop headroom still apply. Custom tuning, main-first and extra arguments restrict the search to the baseline. Split launches use normal placement.

The short screen measures streaming recall, visible latency and decode rate at roughly 4K input tokens. It checks JSON, tool calls, coding and reasoning, then measures concurrent throughput when multiple slots are available. After an unmeasured warm-up request, latency and throughput are medians of three samples with separate prompts, or two on very slow setups. The baseline and finalists run the six Agent tasks and any installed LocalBench probes. A winner must pass JSON and tool checks, pass the Agent tool task, score at least four Agent tasks and pass at least three. Counts of passed quick checks, Agent tasks and correct LocalBench fields must each match or exceed the baseline. These synthetic tests cannot predict every workload.

A changed launch must also beat the unchanged one by a margin. Latency and throughput need at least 5%, or the larger of both measured spreads. Interactive, Coding and Multi Agent need 25% to accept a smaller context, because growing sessions would otherwise require a reload. Desktop Friendly needs 1 GiB more free memory. Coding accepts one more passed quick check instead. Separate launches differ more than repeated requests. If any variant leads, AI Station measures the unchanged launch a second time and keeps its better numbers. A leading variant is measured again too and keeps its worse ones. Without a clear winner the profile keeps the unchanged launch. Results from versions before 2.1.2 stay in the database but no longer apply, and idle tuning measures those models again.

| Profile | Selection |
| --- | --- |
| Interactive | Lowest estimated time to a 128-token answer |
| Coding | Most passed short checks, then lowest latency |
| Multi Agent | Highest aggregate throughput across simultaneous slots |
| Long Context | Largest context with successful recall and reported input covering at least 70% of the window |
| Desktop Friendly | Most free GPU memory observed at the low point of the short screen |

On a routed worker launch, requests above 32K prefer Long Context. Helper and concurrent requests prefer Multi Agent. Coding, review, debugging, orchestration and reasoning prefer Coding. Other requests use Desktop Friendly on a display GPU and Interactive elsewhere. Compatible warm workers can continue serving requests. Direct model launches use the normal planner. A profile must cover current demand and match the model, GPU, display use, backend, build, settings and probes. The pool replans against current memory and verifies the launch before applying it. Missing or incompatible profiles fall back to regular planning. **Routing** shows the applied profile on the resident worker.

Results stay in `ai-station.tuning.sqlite3` beside settings. They include parameters, timings and scores. They exclude generated answers, prompts and executable launch commands. Cancelled or unsuccessful runs leave existing profiles intact. To add up to four optional LocalBench Challenge probes, run the following from the AI Station checkout with a trusted LocalBench checkout and restart the pool.

```sh
python tools/import_localbench.py /path/to/LocalBench --tuning
```

This also refreshes the model scores described below. The separate `ai-station.tuning-probes.json` contains prompts and expected answers for local validation only. The importer picks one task per category that your imported runs solve mostly, but not always, within a moderate output length. Tasks that every model fails or solves cannot reveal a regression. Each probe scores four fields and uses up to 8192 output tokens, fewer on slow setups or small contexts. If the unchanged launch scores zero, **Optimize** marks the probes as no evidence. They are a subset of the Challenge suite. Remove this file and restart the pool to return to Agent-only validation.

## Measure agent performance

Run **Optimize → Agent**. Quick probes run first. The six additional tasks cover a Python clamp repair, unit test vectors, a two-file rename, code review, two ordered mock tool calls and retrieval across a multi-turn history. The runner uses disposable files with fixed names. It evaluates a closed min/max expression language against test inputs and never executes model-provided Python or shell commands. Tool results are synthetic. This small sample cannot establish production accuracy.

History stores the verdict and elapsed seconds for each task. Seconds per success divides total agent-task time, including failed attempts, by the number passed. It excludes loading and quick probes.

| Label | Rule |
| --- | --- |
| Untested | Fewer than four scored tasks |
| Recommended | At least five passes including repair and tool use |
| Limited | At least three passes without meeting the recommendation rule |
| Unsuitable | Fewer than three passes with at least four scored tasks |

The dashboard checks idle, already loaded models after two minutes by default. It checks each model and build once, without loading cold models. New work cancels background checks at the next cancellation point. An in-progress non-streaming call may take time to finish. Disable this for the session in **Optimize**. Manual Agent runs can load cold models. Full suite keeps its separate quality and slot trials.

## Import LocalBench evidence

From the AI Station source checkout, point the importer at a trusted LocalBench checkout containing local results. The command imports that checkout's Python scorer.

```sh
python tools/import_localbench.py /path/to/LocalBench
```

The importer calls `localbench.challenge_score.score` on complete local Challenge 2.1 runs in `runs/v2` and also imports completed opt-in Cybersecurity runs from `runs/cyber` when present. It checks eligibility, excludes external references and requires the recorded pool model to match the alias. It selects the latest eligible run per model. The JSON snapshot beside the settings file contains only model IDs, timestamps, Core percentages, selected category rates and aggregate Cybersecurity scores. Original runs stay in LocalBench. Specify `--settings /path/to/ai-station.json` for a custom location. Repeat the import after new runs and restart the pool. Remove `ai-station.localbench.json` to stop using it. LocalBench scores are model-level evidence and can span different engine builds.

## Use multiple hosts

AI Station distributes whole chat requests across independent OpenAI-compatible servers. Each worker owns its model and context. This does not split one model across machines.

Create `ai-station.peers.json` next to `ai-station.json` on the routing host and restart the automatic pool. Configure a trusted HTTPS origin without a path. Plain HTTP is limited to loopback IPs for same-host workers and local tunnels.

```json
[
  {
    "name": "lab",
    "origin": "https://inference.example.org",
    "model": "exact-installed-model-id",
    "context": 32768,
    "slots": 2,
    "key_env": "AI_STATION_PEER_LAB"
  }
]
```

Use a concrete model ID on the peer. Supply its optional bearer key through the named process environment variable at launch. Never put keys in the file or URL. The client key is not forwarded. A missing configured key disables that peer. The dashboard shows local admission capacity. Check the endpoint with a test request.

Select `station/host/lab` from `/v1/models` for explicit requests. Only text chat completions are supported. Add `"overflow": ["station/auto", "station/subagent"]` to that peer only if those profiles may send **complete request bodies including messages and tool definitions** to that server. Manual GPU pins and restricted profiles prevent automatic overflow. Direct local model requests stay local. Manage peer access as part of the routing host's API access policy.

Overflow considers the least occupied peer first when the local shortlist is saturated, absent or exhausted. A peer can accept up to the configured concurrent request count. A failed connection, upstream 5xx, authorization failure or rate limit triggers a 30-second cooldown. The router can try another eligible worker before response headers. A started stream is never replayed. Remove the peer file and restart the pool to return to local-only operation.
