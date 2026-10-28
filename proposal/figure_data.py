"""Data for the proposal's calibration-curve figure: stage 2 of bigfive_pilot (no-preamble arm), per domain and
written step, the mean percentile on three measures:
- the story judge, which reads the persona text;
- the scene judge, which reads the character's replies to 21 scenes;
- the BFI-2 self-report.
Both judge models are pooled. Run with the bigfive_pilot env (it needs the item file and prompts.py); writes
figure/curves.json, which make_figure.py plots."""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bigfive_pilot"))
import analyze  # noqa: E402
import prompts as P  # noqa: E402

profiles = [p for p in P.load_json("profiles.json") if not p["preamble"] and not p["id"].startswith("B_")]
insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
meas = analyze.measures(analyze.load(P.HERE / "results" / "calib.jsonl"), insts)
measures = {"read": ("story_qwen", "story_gemma"), "acted": ("judge_all_qwen", "judge_all_gemma"), "self": ("bfi2",)}
out = {}
for d in P.DOMAINS:
    cells = defaultdict(list)
    for p in profiles:
        c = p["cells"][d]
        if c:
            for name, keys in measures.items():
                cells[(name, c[0])] += [meas[p["id"]][k][d] for k in keys if k in meas[p["id"]]]
    out[d] = {name: [round(st.mean(cells[(name, s)]), 1) for s in P.STEPS] for name in measures}
(HERE / "figure" / "curves.json").write_text(json.dumps({"steps": list(P.STEPS), "domains": out}, indent=1) + "\n")
print(json.dumps(out["C"]), json.dumps(out["E"]))
