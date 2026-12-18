"""Numbers behind Figure 1 and the second paragraph of the introduction: untrained OLMo 3 7B acts a persona close to its
own default.

(a) One character, G001 in the numeric format (Claire Dawson): her targets and her acted level, the mean of the Qwen and
    Gemma scene judges over all 21 scenes, plus her reply to scene s05 (a friend cancels plans).
(b) Over the 40 held-out personas in the numeric format, the mean target and mean acted level for careless (C < 35),
    rude (A < 35) and anxious (N > 65) characters, next to the same personas with no trait text (the model's default).

Reads bigfive_pilot/results/methods_olmo3.jsonl only; needs no questionnaire data.
Usage: python3 analysis/fig1_default_pull.py
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bigfive_pilot"))
import prompts as P  # noqa: E402

JUDGES = ("qwen", "gemma")
EXAMPLE, SCENE = "G001_num", "s05"
BANDS = (("C", "careless", lambda t: t < 35), ("A", "rude", lambda t: t < 35), ("N", "anxious", lambda t: t > 65))


def main():
    profiles = {p["id"]: p for p in json.loads((ROOT / "bigfive_pilot/profiles_methods.json").read_text())}
    judged, reply = {}, None
    for line in (ROOT / "bigfive_pilot/results/methods_olmo3.jsonl").open():
        r = json.loads(line)
        if r["kind"] == "judge_all" and r["judge"] in JUDGES and r["valid"]:
            judged.setdefault(r["profile"], {})[r["judge"]] = P.parse_judge(r["output"])
        elif r["kind"] == "scene" and r["id"] == f"{EXAMPLE}/{SCENE}" and r["valid"]:
            reply = r["output"]
    acted = {pid: {d: st.mean(v[j][d] for j in JUDGES) for d in P.DOMAINS}
             for pid, v in judged.items() if all(j in v for j in JUDGES)}

    t = profiles[EXAMPLE]["targets"]
    print(f"(a) {EXAMPLE}: " + "  ".join(f"{d} target {t[d]:.0f} acted {acted[EXAMPLE][d]:.0f}" for d in P.DOMAINS))
    print(f"    reply to {SCENE}: {reply}")
    print("(b) numeric format, 40 held-out personas (no trait text = the same personas without trait text)")
    for d, name, inside in BANDS:
        ids = [pid for pid, p in profiles.items() if p["method"] == "num" and pid in acted and inside(p["targets"][d])]
        base = [pid.replace("_num", "_none") for pid in ids if pid.replace("_num", "_none") in acted]
        print(f"    {name:<8} ({d}) n={len(ids):>2}  target {st.mean(profiles[i]['targets'][d] for i in ids):5.1f}"
              f"  acted {st.mean(acted[i][d] for i in ids):5.1f}  no trait text {st.mean(acted[i][d] for i in base):5.1f}")


if __name__ == "__main__":
    main()
