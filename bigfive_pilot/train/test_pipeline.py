"""Tests for the fine-tuning pipeline's data side: targets, training profiles and their held-out text, best-of-n jobs
through calib.run, reply judging, selection and the seen/held-out evaluation. No model, GPU or torch: run with plain
python3 (python3 train/test_pipeline.py), or with pytest where it exists. The training side is test_smoke.py."""
import copy
import importlib.util
import json
import random
import statistics as st
import tempfile
from collections import Counter
from pathlib import Path

import common  # first: keeps train/ after the standard library on sys.path (select.py)
import subprocess  # noqa: E402  (after common, so the standard library's select is the one imported)
import sys  # noqa: E402

import bon  # noqa: E402
import calib  # noqa: E402
import eval_split  # noqa: E402
import make_profiles_train as M  # noqa: E402
import prompts as P  # noqa: E402
import sft  # noqa: E402  (no torch at import)

_spec = importlib.util.spec_from_file_location("pf_select", common.HERE / "select.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

PARAGRAPHS = P.load_paragraphs()
TABLE = M.cell_targets(PARAGRAPHS, M.readings())  # no split: every version trains
SPLIT = M.mark(copy.deepcopy(TABLE), M.holdout_cells(M.HOLDOUT, TABLE))  # the default: B and D held out
GATE = P.load_json("profiles_gate.json")
AVOID = [p for f in M.AVOID for p in P.load_json(f)]
PLACEHOLDER = json.loads(common.PLACEHOLDER.read_text())


def test_targets_are_the_mean_story_reading_over_judges_and_profiles():
    for d, (step, v) in (("C", ("M", "A")), ("O", ("L4", "D")), ("N", ("M+", "B"))):
        xs = []
        for res, prof in M.SOURCES:
            cells = {p["id"]: p["cells"][d] for p in P.load_json(prof)}
            for line in common.path(res).open():
                r = json.loads(line)
                if r["kind"] == "story" and r["valid"] and cells.get(r["profile"]) == [step, v]:
                    xs.append(P.parse_judge(r["output"])[d])
        assert xs and TABLE[d][step][v] == {"target": round(st.mean(xs), 2), "sd": round(st.pstdev(xs), 2),
                                            "n": len(xs)}, (d, step, v)
    assert all(0 <= c["target"] <= 100 and c["n"] >= 8 for t in TABLE.values() for s in t.values() for c in s.values())
    # every cell the paragraphs hold has a target, including the stage 3 lean steps and pole versions
    assert sum(len(v) for t in TABLE.values() for v in t.values()) == 150
    assert set(TABLE["O"]["L4"]) == set("ABCD") and set(TABLE["A"]["H4"]) == set("AB") and "B" in TABLE["E"]["M-"]


def check_profiles(profiles, n, table):
    assert len(profiles) == n and len({p["id"] for p in profiles}) == n
    per_step = n // len(P.SCALE)
    for d in P.DOMAINS:
        steps = Counter(p["cells"][d][0] for p in profiles)
        assert set(steps) == set(P.SCALE) and set(steps.values()) <= {per_step, per_step + 1}, (d, steps)
        for step in P.SCALE:
            vs = Counter(p["cells"][d][1] for p in profiles if p["cells"][d][0] == step)
            assert set(vs) == set(M.trained(table[d], step)) and max(vs.values()) - min(vs.values()) <= 1, (d, step)
    assert max(Counter(p["shell"] for p in profiles).values()) - min(Counter(p["shell"] for p in profiles).values()) <= 1
    gate = {M.combo(g) for g in AVOID if all(g["cells"][d] for d in P.DOMAINS)}
    assert len({M.combo(p) for p in profiles}) == n  # every persona has its own text combination
    for p in profiles:
        assert M.combo(p) not in gate and not p["preamble"] and sorted(p["order"]) == sorted(P.DOMAINS)
        assert p["targets"] == {d: TABLE[d][p["cells"][d][0]][p["cells"][d][1]]["target"] for d in P.DOMAINS}


def test_training_profiles_balance_steps_versions_and_shells_and_avoid_earlier_combinations():
    for table in (TABLE, SPLIT):
        profiles = M.build(220, 1, table, AVOID)
        check_profiles(profiles, 220, table)
        # an earlier profile with the first profile's combination forces a swap, and the balance holds
        again = M.build(220, 1, table, AVOID + [{"cells": profiles[0]["cells"]}])
        assert M.combo(again[0]) != M.combo(profiles[0])
        for d in P.DOMAINS:
            assert Counter(tuple(p["cells"][d]) for p in again) == Counter(tuple(p["cells"][d]) for p in profiles)
    # within the training set too: with A only and 11 steps there are 11^5 combinations, so 2,000 profiles collide
    # often (about 12 expected pairs) and every collision has to be resolved
    only_a = M.mark(copy.deepcopy(TABLE), M.holdout_cells(["B", "C", "D"], TABLE))
    many = M.build(2000, 7, only_a, [])
    assert len({M.combo(p) for p in many}) == 2000
    for d in P.DOMAINS:
        assert set(Counter(p["cells"][d][0] for p in many).values()) <= {2000 // 11, 2000 // 11 + 1}
    check_profiles(json.loads(M.OUT.read_text()), 1000, SPLIT)  # the written file, under the default split


def test_held_out_versions_never_appear_in_training_profiles():
    held = M.holdout_cells(M.HOLDOUT, TABLE)
    # the default: version B of every v1 step and lean paragraph, and version D of the stage 3 pole versions
    assert held == {(d, s, v) for d in P.DOMAINS for s in P.SCALE for v in TABLE[d][s] if v in "BD"}
    assert len(held) == 75 and all(M.trained(SPLIT[d], s) for d in P.DOMAINS for s in P.SCALE)
    assert M.trained(SPLIT["O"], "L4") == ["A", "C"] and M.trained(SPLIT["A"], "M+") == ["A"]
    for profiles in (M.build(220, 4, SPLIT, AVOID), json.loads(M.OUT.read_text())):
        used = {(d, *p["cells"][d]) for p in profiles for d in P.DOMAINS}
        assert not used & held and not common.heldout_uses(profiles, common.load_cells())
        assert used == {(d, s, v) for d in P.DOMAINS for s in P.SCALE for v in M.trained(SPLIT[d], s)}
    # targets.json records the split: every cell's split, and the spec with the held-out versions per step
    meta = json.loads(common.TARGETS.read_text())
    assert meta["holdout"]["spec"] == list(M.HOLDOUT)
    assert meta["holdout"]["heldout"]["O"]["L4"] == ["B", "D"] and meta["holdout"]["heldout"]["A"]["M"] == ["B"]
    assert {k: c["split"] for k, c in common.load_cells().items()} == {
        (d, s, v): c["split"] for d in P.DOMAINS for s in P.SCALE for v, c in SPLIT[d][s].items()}
    # other specs; a spec that leaves a step with no training version, or names nothing, is refused
    assert M.holdout_cells(["none"], TABLE) == set()
    assert M.holdout_cells(["O:D"], TABLE) == {("O", s, "D") for s in P.SCALE if "D" in TABLE["O"][s]}
    assert M.holdout_cells(["C:H1:B"], TABLE) == {("C", "H1", "B")}
    for bad in (["A", "B"], ["C:H1:A", "C:H1:B"], ["X"], ["Q:B"], ["C:H9:B"]):
        try:
            M.holdout_cells(bad, TABLE)
            raise AssertionError(f"accepted {bad}")
        except SystemExit:
            pass
    # a training profile with a held-out cell is caught, and bon.py gen refuses such profiles
    sneaky = copy.deepcopy(json.loads(M.OUT.read_text())[:2])
    sneaky[1]["cells"]["E"] = ["M", "B"]
    assert common.heldout_uses(sneaky, common.load_cells()) == [(sneaky[1]["id"], "E", "M", "B")]
    pull = P.load_json("profiles_pull.json")  # v1 A and B: half of its cells are held out
    out = subprocess.run([sys.executable, str(common.HERE / "bon.py"), "gen", "--run", "train/results/none",
                          "--profiles", "profiles_pull.json", "--dry-run"], capture_output=True, text=True,
                         cwd=common.PILOT)
    assert out.returncode != 0 and "held out of training" in out.stderr, out.stderr
    assert len(common.heldout_uses(pull, common.load_cells())) == 360


def test_gen_jobs_have_calib_shape_ids_and_the_scene_prompt():
    profiles = M.build(22, 2, SPLIT, GATE)[:3]
    jobs = bon.gen_jobs(profiles, PARAGRAPHS, PLACEHOLDER, 8)
    assert len(jobs) == 3 * len(PLACEHOLDER) * 8 and len({j["id"] for j in jobs}) == len(jobs)
    j = jobs[13]
    p, s = profiles[0], PLACEHOLDER[1]
    assert j["id"] == f"{p['id']}/{s['id']}/k5" and (j["profile"], j["scene"], j["sample"]) == (p["id"], s["id"], 5)
    # the same prompt, kind and token budget as calib.py's own scene job for this profile and scene
    insts = {name: P.load_instrument(name) for name in ("bfi2", "ipip50")}
    ref = next(c for c in calib.character_jobs([p], PARAGRAPHS, [s], insts) if c["kind"] == "scene")
    assert {k: j[k] for k in ("kind", "profile", "prompt", "max_new_tokens")} == {
        k: ref[k] for k in ("kind", "profile", "prompt", "max_new_tokens")}
    assert j["prompt"] == P.scene_prompt(P.persona(p, PARAGRAPHS), s["text"])
    # a scene subset: k scenes, every domain met, stable per profile, in the file's order
    scenes = [{"id": f"y{i:02d}", "aim": d, "text": f"scene {i}"} for i, d in enumerate("OCEAN" * 6)]
    sub = bon.pick_scenes(p, scenes, 10, 0)
    assert len(sub) == 10 and set(Counter(s["aim"] for s in sub).values()) == {2}
    assert sub == bon.pick_scenes(p, scenes, 10, 0) and sub == sorted(sub, key=scenes.index)
    assert bon.pick_scenes(p, scenes, None, 0) == scenes


def fake_vllm(reply):
    def generate(part, sampling):
        texts = [reply(j) for j in part]
        return texts, sum(len(t.split()) for t in texts), "fake"
    return generate


def test_samples_and_judge_records_run_through_calib_run_and_selection_picks_and_pairs():
    profiles = M.build(22, 3, SPLIT, GATE)[:2]
    scenes = [s for s in PLACEHOLDER if s["id"] in ("x01", "x03", "x06")]  # C, A, E A
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        bon.freeze(run, "profiles.json", profiles)
        bon.freeze(run, "scenes.json", scenes)
        common.write_json(run / "versions_gen.json", {"args": {"n": 4}})
        jobs = bon.gen_jobs(profiles, PARAGRAPHS, scenes, 4)
        records = []
        calib.run(jobs, records, fake_vllm(lambda j: f"reply {j['id']}"), 5, calib.SAMPLING,
                  run / "samples.0of2.jsonl", {}, "olmo3/vllm")
        r = json.loads((run / "samples.0of2.jsonl").open().readline())
        assert {"id", "kind", "profile", "scene", "sample", "valid", "model", "prompt", "output", "attempt"} <= set(r)
        samples = bon.valid_samples(run)
        assert len(samples) == len(jobs)
        # judge ratings on the aimed domains: the target moved toward the middle by an offset (so |error| = offset)
        offsets = {  # (profile index, scene): {sample k: (qwen offset, gemma offset)}
            "x01": {0: (40, 42), 1: (20, 22), 2: (5, 7), 3: (30, 32)},  # best k2, worst k0: a DPO pair
            "x03": {k: (30, 30) for k in range(4)},  # all equally off: no SFT target, no pair
            "x06": {0: (0, 30), 1: (30, 0), 2: (12, 12), 3: (14, 14)},  # judges disagree on k0 vs k1
        }
        by_id = {p["id"]: p for p in profiles}

        def judge(judge_name):
            i = common.JUDGES.index(judge_name)

            def reply(j):
                t, dom = by_id[j["profile"]]["targets"], common.aim(next(s for s in scenes if s["id"] == j["scene"]))
                off = offsets[j["scene"]][j["sample"]][i]
                vals = {d: min(100, max(0, round(t[d] + (off if t[d] < 50 else -off)))) if d in dom else 50
                        for d in P.DOMAINS}
                return "\n".join(f"{d}: {vals[d]}" for d in P.DOMAINS)
            return reply

        for jn in common.JUDGES:
            jj = bon.judge_jobs(samples, scenes, jn)
            assert jj[0]["id"] == f"{jj[0]['sample_id']}/reply_{jn}" and jj[0]["kind"] == "judge_reply"
            scene = next(s for s in scenes if s["id"] == jj[0]["scene"])
            assert jj[0]["prompt"] == P.reply_judge_prompt(scene["text"], f"reply {jj[0]['sample_id']}")
            calib.run(jj, [], fake_vllm(judge(jn)), 7, calib.GREEDY, run / f"reply_{jn}.jsonl", {}, f"{jn}/vllm")
        rows, sft_rows, dpo_rows, lines = S.select(run, margin=15, tol=10)
        rows = {r["id"]: r for r in rows}
        for p in profiles:
            a, b, c = rows[f"{p['id']}/x01"], rows[f"{p['id']}/x03"], rows[f"{p['id']}/x06"]
            assert (a["best"], a["worst"], a["keep_sft"], a["pair"]) == (2, 0, True, True)
            assert b["spread"] == 0 and not b["keep_sft"] and not b["pair"]
            assert c["best"] == 2 and c["keep_sft"] and not c["agree"] and not c["pair"]
        assert len(sft_rows) == 4 and len(dpo_rows) == 2
        d = next(x for x in dpo_rows if x["profile"] == profiles[0]["id"])
        assert d["chosen"] == f"reply {profiles[0]['id']}/x01/k2" and d["rejected"] == f"reply {profiles[0]['id']}/x01/k0"
        assert d["prompt"] == P.scene_prompt(P.persona(profiles[0], PARAGRAPHS), scenes[0]["text"])
        text = "\n".join(lines)
        assert "usable spread: 2 of 6 items" in text and "margin >= 15:" in text and "noise SD" in text


def test_reader_skips_a_cut_line_and_repair_restores_appends():
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "x.jsonl"
        f.write_text('{"id": 1}\n{"id": 2}\n{"id": 3, "out')
        assert [r["id"] for r in common.read_jsonl(f)] == [1, 2]
        common.repair_tail(f)
        with f.open("a") as g:
            g.write('{"id": 4}\n')
        assert [r["id"] for r in common.read_jsonl(f)] == [1, 2, 4]


def test_training_scenes_may_not_repeat_an_evaluation_scene():
    scenes, src = common.load_train_scenes(common.PLACEHOLDER)
    assert src == common.PLACEHOLDER and len(scenes) == 6
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "s.json"
        f.write_text(json.dumps(PLACEHOLDER + [{"id": "z1", "aim": "C", "text": P.load_scenes()[0]["text"]}]))
        try:
            common.load_train_scenes(f)
            raise AssertionError("accepted an evaluation scene")
        except SystemExit as e:
            assert "repeat an evaluation scene" in str(e)


def test_freeze_allows_new_entries_but_not_changed_ones():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        bon.freeze(run, "profiles.json", [{"id": "a", "x": 1}])
        bon.freeze(run, "profiles.json", [{"id": "a", "x": 1}, {"id": "b", "x": 2}])
        assert [p["id"] for p in json.loads((run / "profiles.json").read_text())] == ["a", "b"]
        try:
            bon.freeze(run, "profiles.json", [{"id": "a", "x": 9}])
            raise AssertionError("accepted a changed profile")
        except SystemExit as e:
            assert "differ" in str(e)


def test_held_out_profiles_do_not_depend_on_which_others_are_present():
    ids = [f"T{k:04d}" for k in range(1, 1001)]
    held = sft.held_out(ids, 0.05, 0)
    assert 30 <= len(held) <= 70 and held == sft.held_out(list(reversed(ids)), 0.05, 0)
    assert sft.held_out(ids[:500], 0.05, 0) == {p for p in held if p in ids[:500]}
    assert len(sft.held_out(ids[:3], 0.05, 0)) == 1 and sft.held_out(ids, 0, 0) == set()
    items = [{"profile": p, "id": f"{p}/x"} for p in ids[:40]]
    train, ev, h = sft.split(items, 0.1, 0)
    assert len(train) + len(ev) == 40 and {x["profile"] for x in ev} == set(h) and not set(h) & {
        x["profile"] for x in train}


def test_eval_split_takes_scene_minus_story_per_cell_and_splits_seen_from_held_out():
    cells = common.load_cells()
    profiles = [{"id": "P1", "cells": {"O": ["M", "A"], "C": ["L2", "B"], "E": None, "A": ["H1", "A"], "N": ["M", "B"]}},
                {"id": "P2", "cells": {"O": ["M", "B"], "C": ["L2", "A"], "E": ["H4", "D"], "A": None, "N": None}},
                {"id": "P3", "cells": {d: ["M", "A"] for d in P.DOMAINS}}]  # rated by one judge only: left out
    scene = {"P1": {"qwen": (60, 40, 50, 80, 50), "gemma": (50, 30, 50, 90, 70)},
             "P2": {"qwen": (55, 20, 70, 50, 50), "gemma": (45, 30, 80, 50, 50)},
             "P3": {"qwen": (50,) * 5}}
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "r.jsonl"
        with f.open("w") as g:
            for pid, by in scene.items():
                for judge, vals in by.items():
                    out = "\n".join(f"{d}: {v}" for d, v in zip(P.DOMAINS, vals))
                    g.write(json.dumps({"id": f"{pid}/judge_all_{judge}", "kind": "judge_all", "profile": pid,
                                        "judge": judge, "valid": True, "output": out}) + "\n")
        rows, rated = eval_split.gaps(f, profiles, cells)
    assert rated == 2 and len(rows) == 7
    t = lambda d, s, v: cells[(d, s, v)]["target"]
    want = sorted([("O", "train", 55 - t("O", "M", "A")), ("C", "heldout", 35 - t("C", "L2", "B")),
                   ("A", "train", 85 - t("A", "H1", "A")), ("N", "heldout", 60 - t("N", "M", "B")),
                   ("O", "heldout", 50 - t("O", "M", "B")), ("C", "train", 25 - t("C", "L2", "A")),
                   ("E", "heldout", 75 - t("E", "H4", "D"))])
    got = sorted((d, sp, g) for d, sp, _, g in rows)
    assert [(d, sp) for d, sp, _ in got] == [(d, sp) for d, sp, _ in want]
    assert all(abs(a[2] - b[2]) < 1e-9 for a, b in zip(got, want))
    lines = eval_split.table([("run", rows)], bands=False)
    assert any(line.startswith("O      seen") and line.split()[2] == "1" for line in lines)


def test_select_py_does_not_shadow_the_standard_library():
    import select as std
    assert hasattr(std, "select") and not hasattr(std, "choose")
    out = subprocess.run([sys.executable, str(common.HERE / "select.py"), "--help"], capture_output=True, text=True)
    assert out.returncode == 0 and "DPO" in out.stdout, out.stderr


if __name__ == "__main__":
    random.seed(0)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
