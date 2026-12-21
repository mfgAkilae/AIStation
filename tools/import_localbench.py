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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="Trusted LocalBench source checkout")
    parser.add_argument("--settings", type=Path, help="AI Station settings file")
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
    print(f"Imported {len(models)} LocalBench results into {dest}")


if __name__ == "__main__":
    main()
