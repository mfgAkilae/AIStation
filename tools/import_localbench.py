"""Re-score local LocalBench Challenge runs. Export aggregates, never response text."""

import argparse
import json
from pathlib import Path
import sys
import tempfile


def collect(directory, score):
    models = {}
    for path in directory.glob("*.json"):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("version") != "2.1" or run.get("external") or run.get("state") != "complete":
            continue
        model = (run.get("slot") or {}).get("model")
        if not model or model != run["alias"] or not run.get("finished"):
            continue
        result = score(run)
        if not result["eligible"] or run["finished"] <= models.get(model, {}).get("finished", ""):
            continue
        models[model] = dict(finished=run["finished"], core=round(result["score"], 2),
                             rates={k: round(v, 2) for k, v in result["rates"].items()
                                    if k in {"Math", "Logic", "Code", "Planning", "Reading", "Routing", "State"}})
    return models


def choose(tasks, results, limit=4):
    """Pick probes that local models solve mostly, but not always. All-zero tasks show nothing."""
    chosen = {}
    for task in tasks:
        rows = [r[task.id] for r in results]
        if not isinstance(task.expected, list) or len(task.expected) != 4 or task.category in ("Deutsch", "Prosa"):
            continue
        if not all(r["finish"] == "stop" and r["tokens"] for r in rows):
            continue
        tokens = sorted(r["tokens"] for r in rows)[len(rows)//2]
        share = sum(r["points"] for r in rows) / (4*len(rows))
        if tokens > 4500 or not .5 <= share < 1:
            continue
        # Closest to three quarters solved leaves room to notice both directions.
        rank = abs(share - .75), tokens, task.id
        if task.category not in chosen or rank < chosen[task.category][0]:
            chosen[task.category] = rank, task
    return [task for _, task in sorted(chosen.values(), key=lambda c: c[0])[:limit]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Trusted LocalBench source checkout")
    parser.add_argument("--settings", type=Path, help="AI Station settings file")
    parser.add_argument("--tuning", action="store_true", help="Export up to four validation probes for local tuning")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from ai_station.config import settings_path
    sys.path.insert(0, str(args.checkout.resolve(strict=True)))
    from localbench.challenge_score import score
    models = collect(args.checkout / "runs" / "v2", score)
    if not models:
        parser.error("No complete local Challenge 2.1 runs with a stable pool ID")
    dest = (args.settings or settings_path()).with_suffix(".localbench.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, delete=False) as out:
        json.dump({"version": "2.1", "models": models}, out, indent=2)
    Path(out.name).replace(dest)
    if args.tuning:
        from localbench import challenge
        runs = []
        for path in (args.checkout / "runs" / "v2").glob("*.json"):
            run = json.loads(path.read_text(encoding="utf-8"))
            if (run.get("slot") or {}).get("model") in models and run.get("finished") == models[run["alias"]]["finished"]:
                tokens = {row["task"]: row.get("tokens") for row in run["rows"]}
                runs.append({k: dict(v, tokens=tokens.get(k)) for k, v in score(run)["results"].items()})
        probes = [dict(prompt=challenge.isolated_prompt(task), expected=task.expected, fields=task.fields.split())
                  for task in choose(challenge.ISOLATED_TASKS, runs)]
        if not probes:
            parser.error("No LocalBench task separates the imported runs")
        probe_path = (args.settings or settings_path()).with_suffix(".tuning-probes.json")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=dest.parent, delete=False) as out:
            json.dump(probes, out)
        Path(out.name).replace(probe_path)
        print(f"Exported {len(probes)} tuning probes to {probe_path}")
    print(f"Imported {len(models)} LocalBench results into {dest}")


if __name__ == "__main__":
    main()
