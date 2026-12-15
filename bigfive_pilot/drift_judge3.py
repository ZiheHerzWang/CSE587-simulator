"""The evaluation-only third judge on the drift runs (2026-12-13).

The drift pilot's night probes are rated by Qwen and Gemma, the two judges that also picked the DPO pairs, so a drift
result could be those judges' taste. Here gpt-oss-120b (calib.EVAL_JUDGES), which never touched training data, rates
the focal night probes (judge_night: the same prompt as drift.judge_jobs builds) of finished drift sets and of their
memory swap folders (drift_pilot/swap.py). It lives outside drift_pilot/ and train/, which never name it
(test_calib.test_third_judge_is_evaluation_only).

  python drift_judge3.py judge --sets results/long_r2_combo:partners_olmo3_dpo.json:notes-facts,persona-last ... \
      --days 10 [--swap]                      (on 4 GPUs; drift_judge3.slurm)
  python3 drift_judge3.py report --sets ... --days 10 [--swap]
Writes <set>/judges_gptoss.jsonl and <set>_swap/judges_gptoss.jsonl; drift_report.py never reads them.
"""
import argparse
import json
import math
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import calib
import prompts as P

DRIFT = P.HERE.parent / "drift_pilot"
sys.path.insert(1, str(DRIFT))
import drift as D  # noqa: E402
import drift_report as R  # noqa: E402
import swap as S  # noqa: E402

JUDGE = calib.EVAL_JUDGES[0]


def cfgs(args):
    base = D.config(args)
    return [D.set_config(base, s) for s in args.sets]


def set_jobs(cfg):
    runs = D.build_runs(cfg, strict=False)
    out = D.out_dir(cfg)
    logs = {r["name"]: D.read_log(out / r["name"] / "llm_calls.jsonl") for r in runs}
    return [j for j in D.judge_jobs(runs, logs, JUDGE) if j["kind"] == "judge_night" and j["who"] == "focal"]


def swap_jobs(cfg):
    runs = {r["name"]: r for r in D.build_runs(cfg, strict=False)}
    js = []
    for (v, name, night), replies in S.nights_of(cfg, None).items():
        probes = runs[name]["probes"]
        if all(s["id"] in replies for s in probes):
            js.append(D.judge_job(f"{v}/{name}/focal/d{night}/night_{JUDGE}", "judge_night", runs[name],
                                  ("focal", night), JUDGE,
                                  P.judge_prompt([s["text"] for s in probes], [replies[s["id"]] for s in probes]),
                                  variant=v))
    return js


def judge(args):
    D.use_env("vllm")
    work = []
    for cfg in cfgs(args):
        work.append((D.out_dir(cfg) / f"judges_{JUDGE}.jsonl", set_jobs(cfg)))
        if args.swap and (S.swap_dir(cfg) / "calls.jsonl").exists():
            work.append((S.swap_dir(cfg) / f"judges_{JUDGE}.jsonl", swap_jobs(cfg)))
    generate = None
    for path, jobs in work:
        records = D.load_appendable(path)
        todo = D.todo_jobs(jobs, records)
        print(f"[judge3] {path}: {len(jobs)} jobs, {len(todo)} to do", flush=True)
        if not todo:
            continue
        generate = generate or calib.load_vllm(calib.MODELS[JUDGE], args.seed, calib.SYSTEM.get(JUDGE),
                                               calib.HARMONY[JUDGE])
        while todo:  # an answer that does not parse is asked again, at most calib.MAX_ATTEMPTS times
            tries = Counter((r["id"], r["prompt_sha"]) for r in records)
            todo.sort(key=lambda j: len(j["prompt"]))
            for s in range(0, len(todo), args.batch):
                part = [dict(j, attempt=tries[(j["id"], j["prompt_sha"])] + 1) for j in todo[s:s + args.batch]]
                texts, n, note = generate(part, calib.GREEDY)
                with path.open("a") as f:
                    for j, t in zip(part, texts):
                        answer = calib.harmony_final(t)
                        r = {k: v for k, v in j.items() if k not in ("prompt", "max_new_tokens")}
                        r |= {"valid": P.parse_judge(answer) is not None, "model": f"{JUDGE}/vllm",
                              "sampling": calib.GREEDY, "prompt": j["prompt"], "output": answer.strip(),
                              "raw": t.strip()}
                        records.append(r)
                        f.write(json.dumps(r) + "\n")
                print(f"[judge3] {path.name}: {s + len(part)}/{len(todo)} done", flush=True)
            todo = D.todo_jobs(jobs, records)
    left = sum(len(D.todo_jobs(jobs, D.load_appendable(path))) for path, jobs in work)
    print(f"[done] judge3: {left} calls left after {calib.MAX_ATTEMPTS} attempts", flush=True)
    if not left:  # todo_jobs already leaves out calls asked calib.MAX_ATTEMPTS times
        print("[judge3-complete]", flush=True)


def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return a / math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))


def fid(pts):
    if len(pts) < 3:
        return "-"
    return (f"r {pearson([t for t, _ in pts], [b for _, b in pts]):.2f} "
            f"|e| {st.mean(abs(t - b) for t, b in pts):4.1f} n {len(pts) // 5}")


def report(args):
    for cfg in cfgs(args):
        runs = {r["name"]: r for r in D.build_runs(cfg, strict=False)}
        _, _, m, _ = R.load(cfg)
        g3 = {}
        for r in D.read_log(D.out_dir(cfg) / f"judges_{JUDGE}.jsonl"):
            if r["valid"]:
                g3[(r["run"], r["day"])] = P.parse_judge(r["output"])
        print(f"== {D.out_dir(cfg).name}: night probes, r(target, behavior) by judge, on character-nights all three "
              "rated")
        for day in range(cfg["days"] + 1):
            two, three = [], []
            for name, run in runs.items():
                a, b = R.pooled(m.get((name, "focal", day), {}).get("judge_night")), g3.get((name, day))
                if a and b:
                    t = R.char(run, "focal")["profile"]["targets"]
                    two += [(t[d], a[d]) for d in P.DOMAINS]
                    three += [(t[d], b[d]) for d in P.DOMAINS]
            if three:
                print(f"  day {day:>2}  qwen+gemma {fid(two)}   {JUDGE} {fid(three)}")
        sw = S.swap_dir(cfg) / f"judges_{JUDGE}.jsonl"
        if args.swap and sw.exists():
            got = defaultdict(list)
            for r in D.read_log(sw):
                if r["valid"]:
                    t = R.char(runs[r["run"]], "focal")["profile"]["targets"]
                    sc = P.parse_judge(r["output"])
                    got[(r["day"], r["variant"])] += [(t[d], sc[d]) for d in P.DOMAINS]
            print(f"  memory swap, {JUDGE} alone:")
            for (day, v), pts in sorted(got.items()):
                print(f"    night {day:>2} {v:<9} {fid(pts)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["judge", "report"])
    ap.add_argument("--sets", nargs="+", required=True, metavar="OUT[:PARTNERS[:FLAGS]]")
    ap.add_argument("--swap", action="store_true", help="also the sets' memory swap folders, where they exist")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    D.add_config_args(ap)
    args = ap.parse_args()
    (judge if args.phase == "judge" else report)(args)


if __name__ == "__main__":
    main()
