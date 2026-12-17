"""duo_town runs (replayed read-only from duo_town/results/*/llm_calls.jsonl) -> data_town_couple.json and
data_town_strangers.json for page.py. Model text is shown in English, as for v2 and the couple pilot (user, 2026-10-11).
Usage: python3 build_town.py [results_dir]"""
import datetime, json, sys
from pathlib import Path

ROOT = Path("/scratch/bbmr/zwang60/w2v_video/CSE587/project")
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "duo_town"))
import replay as R
import sim as S
import world as W

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "duo_town" / "results"
VERSIONS = {
    "couple": ("town_couple", "小镇版 · 情侣", "角色自己决定一切（小镇式）；开局是交往两周的情侣，三天",
               {1: "第 1 天 · 10 月 3 日 周六", 2: "第 2 天 · 10 月 4 日 周日", 3: "第 3 天 · 10 月 5 日 周一（工作日）",
                4: "10 月 6 日 周二凌晨"}),
    "strangers": ("town_strangers", "小镇版 · 陌生人", "角色自己决定一切（小镇式）；刚搬进来的陌生室友，四天",
                  {1: "第 1 天 · 9 月 5 日 周六", 2: "第 2 天 · 9 月 6 日 周日", 3: "第 3 天 · 9 月 7 日 周一（劳动节）",
                   4: "第 4 天 · 9 月 8 日 周二（工作日）", 5: "9 月 9 日 周三凌晨"}),
}
TYPE = {"eat": "吃饭", "snack": "吃点东西", "drink": "喝东西", "bathroom": "洗手间", "sleep": "睡觉", "nap": "小睡",
        "exercise": "运动", "work": "工作", "other": "做事"}
REACT = {"continue": "继续", "talk": "开口说话", "change": "改做别的"}
GIVING = {"generosity": {"high": "大方", "low": "小气"}, "scorekeeping": {"high": "记账", "low": "不记账"}}
LETTER = {"I": "I 内向", "E": "E 外向", "J": "J 计划", "P": "P 随性"}


def place(name, loc):
    if loc is None:
        return "还没到"
    if loc == "common":
        return "厨房/客厅"
    if loc.startswith("out:"):
        return f"外出（{loc[4:]}）" if loc[4:] else "外出"
    return "自己房间" if loc == f"{name}'s room" else loc.replace("'s room", " 的房间")


def build(name, sim):
    sim, n, total = R.replay(RES / name / "llm_calls.jsonl", sim)
    a, b = sim.p
    loc, act, items, texted, last_text = {a: None, b: None}, {a: "", b: ""}, [], [], {}

    def add(**kw):
        kw["s"] = [place(a, loc[a]), act[a], place(b, loc[b]), act[b],
                   loc[a] == loc[b] and loc[a] is not None and not loc[a].startswith("out:")]
        items.append(kw)
        return kw

    for e in sim.events:
        t, who, d = e["type"], e.get("who"), {"day": e["day"], "time": e["time"]}
        if t == "move":
            loc[who] = e["to"]
        elif t == "start":
            act[who] = f"{TYPE[e['kind']]} · {e['what']}"
        elif t == "sleep":
            act[who] = "睡觉" if e["night"] else "小睡"
        elif t in ("wake", "nap_end", "end"):
            act[who] = ""
        if t == "arrive":
            add(k="sys", text=f"{who} 到了公寓" if sim.scenario == "strangers" else f"{who} 早上在家", **d)
        elif t == "plan":
            if not e["items"]:
                continue
            rows = [{"t": f"{x[0]}-{x[1]}", "a": TYPE[x[4]], "d": f"{x[3]}（{place(who, x[2])}）", "k": ""} for x in e["items"]]
            add(k="plan", who=who, today=e["today"], en="", revise=bool(e["why"]), rows=rows, **d)
        elif t == "start":
            add(k="act", who=who, a=f"开始{TYPE[e['kind']]}", d=f"{e['what']}（{place(who, e['place'])}，到 {e['end']}）",
                also="", minor_also=False, minor=e["kind"] in ("bathroom", "drink"), **d)
        elif t == "change":
            add(k="act", who=who, a="临时改做", d=f"{e['what']}（{place(who, e['place'])}，到 {e['end']}）", also="",
                minor_also=False, **d)
        elif t == "react":
            if e["thought"]:
                add(k="think", who=who, src=f"察觉到变化 → {REACT.get(e['react'], e['react'])}", text=e["thought"],
                    en="", **d)
        elif t == "compose":
            if e["thought"]:
                add(k="think", who=who, src="拿着手机", text=e["thought"], en="", **d)
            if e["message"].lower().startswith("none"):
                add(k="act", who=who, a="没发消息", d="", also="", minor_also=False, minor=True, **d)
        elif t == "utterance":
            if e["inner"]:
                add(k="think", who=who, src="读到短信后" if e["kind"] == "text" else "对话中", text=e["inner"], en="", **d)
            if e["kind"] == "text":
                if e["say"]:
                    texted.append((who, e["say"]))
                    last_text[who] = add(k="text", who=who, to=e["to"], text=e["say"], en="", **d)
                else:
                    add(k="act", who=who, a="没回短信", d="", also="", minor_also=False, **d)
            else:
                pause = e.get("pause") or 0
                note = "停顿了很久才说" if pause >= 10 else "停顿了一下" if pause >= 3 else ""
                if e["kind"] == "aside":
                    note = "顺口一句（不展开对话）"
                add(k="say", who=who, to=e["to"], text=e["say"], en="", note=note if e["say"] else "没说话", **d)
        elif t == "reply_in" and who in last_text:
            last_text[who]["delay"] = e["minutes"]
        elif t == "conversation":
            add(k="sys", text=f"这段对话 {e['lines']} 句，约 {e['seconds']} 秒", minor=True, **d)
        elif t in ("unanswered", "unsaid"):
            note = {"unanswered": "对方已经不在了", "unsaid": "没来得及说，对方先开口了"}[t]
            add(k="say", who=who, to="", text=e["say"], en="", note=note, **d)
        elif t == "closing":
            if e["inner"]:
                add(k="think", who=who, src="对话结束后", text=e["inner"], en="", **d)
            add(k="rate", who=who, src="对话结束", v={"好感": e["liking"], "心动": e["romantic"], "心情变化": e["mood"]}, **d)
        elif t == "rating" and e["sample"] == 0:
            add(k="rate", who=who, src="这句之后", v={"好感": e["liking"], "心动": e["romantic"]}, **d)
        elif t == "message":
            if (who, e["text"]) in texted:
                texted.remove((who, e["text"]))
            else:
                last_text[who] = add(k="text", who=who, to=e["to"], text=e["text"], en="", **d)
        elif t == "message_family":
            add(k="fam", who=who, dir="out", to=e["to"], text=e["text"], en="", **d)
        elif t == "family":
            add(k="fam", who=who, dir="in", to="", text=e.get("text", ""), en="", **d)
            if e.get("inner"):
                add(k="think", who=who, src="接电话时", text=e["inner"], en="", **d)
            if e.get("say"):
                add(k="say", who=who, to="家人", text=e["say"], en="", note="电话里", **d)
        elif t == "nightly":
            text = "\n".join(e["thoughts"] + [f"About {sim.p[who].other}: {e['about']}"] * bool(e["about"])
                             + [f"Status: {e['status']}"] * bool(e["status"]))
            add(k="think", who=who, src="睡前", text=text, en="", **d)
            add(k="sys", text=f"{who} 定了 {e['alarm']} 的闹钟" if e.get("alarm") else f"{who} 没定闹钟，大约 {e['wake']} 自然醒", **d)
        elif t == "survey" and e["admin"] == 0:
            add(k="rate", who=who, src="睡前问卷", v={"好感": e.get("liking"), "心动": e.get("romantic"), "信任": e.get("trust"),
                                                    "自在": e.get("comfort"), "心情": e.get("mood"), "关系(1-6)": e.get("relation"),
                                                    "关系满意": e.get("satisfaction"), "烦对方": e.get("annoyed")},
                note=e["impression"], en="", **d)
        elif t == "reflection":
            ins = list(dict.fromkeys(e["insights"]))
            if ins:
                add(k="think", who=who, src="反思", text="\n".join(ins), en="", **d)
        elif t == "decompose":
            add(k="act", who=who, a="细分步骤", d=" → ".join(x for x, _ in e["steps"]), also="", minor_also=False,
                minor=True, **d)
        elif t == "plan_item":
            add(k="sys", text=f"{who} 没做计划里的：{e['what']}", minor=True, **d)
        elif t == "sleep":
            add(k="sys", text=f"{who} {'去睡了' if e['night'] else '去小睡'}（{place(who, e['place'])}）"
                              + (f"，到 {e['alarm']}" if e.get("alarm") else ""), **d)
        elif t == "nap_end":
            add(k="sys", text=f"{who} 小睡醒了（{e['slept_hours']:.1f} 小时）", **d)
        elif t == "wake":
            why = "；".join(e["causes"])
            add(k="sys", text=f"{who} {'被闹钟叫醒' if e.get('alarm') else '醒了'} · 睡了 {e['slept_hours']:.1f} 小时 · "
                              f"睡眠质量 {e['sleep_quality']:.0f}/100" + (f"（{why}）" if why else ""), **d)
        elif t == "night_wakeup":
            add(k="sys", text=f"{who} 夜里醒了一次", minor=True, **d)
        elif t == "repeat_message":
            add(k="sys", text=f"{who} 想再发一遍同样的短信，没有发出去", minor=True, **d)
        elif t == "run_end_bed":
            add(k="sys", text=f"模拟结束，{who} 去睡了", **d)
    last = sim.events[-1] if sim.events else {"day": 1, "time": "--"}
    rows = sim.rows
    together = sum(1 for x, y in zip(rows[::2], rows[1::2]) if x["loc"] == y["loc"] and not x["loc"].startswith("out:")
                   and x["type"] != "sleep" and y["type"] != "sleep")
    tags = {p.name: [LETTER[c] for c in W.LETTERS[p.name]] + [GIVING[ax][pole] for ax, pole in p.giving.items()]
            for p in sim.p.values()}
    seed = name.rsplit("_s", 1)[1]
    pair = " & ".join(sim.p)
    return {"id": name, "people": [a, b], "control": False, "tags": tags, "label": f"{pair} · 种子 {seed}",
            "upto": "结束" if all(p.last_night == sim.days[-1] for p in sim.p.values())
            or any(e["type"] == "run_end_bed" for e in sim.events) else f"第 {last['day']} 天 {last['time']}",
            "calls": n,
            "stats": {"说话": sum(1 for e in sim.events if e["type"] == "utterance" and e["say"] and e["kind"] != "text"),
                      "短信": sum(e["type"] == "message" for e in sim.events),
                      "一起做事": f"{together * 5 / 60:.1f}h"},
            "items": items}


for sc, (vid, label, note, days) in VERSIONS.items():
    runs = []
    for pair in W.PAIRS:
        for seed in (1, 2):
            name = f"{sc}_{pair}_s{seed}"
            if (RES / name / "llm_calls.jsonl").exists():
                runs.append(build(name, S.Sim(sc, pair, seed)))
    data = {"id": vid, "label": label, "note": note, "days": days, "runs": runs,
            "default": max(runs, key=lambda r: r["stats"]["说话"] + r["stats"]["短信"])["id"],
            "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "done": (RES / "sims.DONE").exists(), "zh": False}
    (HERE / f"data_{vid}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    print(f"{vid}:", ", ".join(f"{r['id']} {len(r['items'])} items ({r['upto']})" for r in runs))
