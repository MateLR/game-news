from pathlib import Path
import json
from statistics import mean

data = json.loads(Path(__file__).with_name("results-combined.json").read_text(encoding="utf-8"))
for mode, expected in data["summary"].items():
    rows = [c["runs"][mode] for c in data["cases"] if c["runs"][mode]["outcome"] != "no_text"]
    assert len(rows) == expected["attempted"] == 15
    assert sum(r["outcome"] == "ok" for r in rows) == expected["successful"]
    for field in ("seconds", "calls", "tokens"):
        assert abs(mean(r[field] for r in rows) - expected["mean_"+field]) < .001
    print(mode, expected["successful"], "/", len(rows), expected["mean_tokens"])
