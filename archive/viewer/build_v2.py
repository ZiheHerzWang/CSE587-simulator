"""v2-engine runs (replayed read-only from <experiment>/results/*/llm_calls.jsonl) -> data_<id>.json for page.py.
Usage: python3 build_v2.py [v2|couple] [results_dir]   (default: v2 and its own results folder)"""
import datetime, importlib, json, sys
from pathlib import Path

ROOT = Path("/scratch/bbmr/zwang60/w2v_video/CSE587/project")
EXP = {"v2": ("duo_v2", "run_v2", "v2", "10 秒一步，四天，新的睡眠规则和人情往来性格",
              {1: "第 1 天 · 9 月 5 日 周六", 2: "第 2 天 · 9 月 6 日 周日", 3: "第 3 天 · 9 月 7 日 周一（劳动节）",
               4: "第 4 天 · 9 月 8 日 周二（工作日）", 5: "9 月 9 日 周三凌晨"}),
       "couple": ("duo_couple", "run_couple", "情侣版", "开局已是交往两周的情侣，三天（周末加一个工作日）",
                  {1: "第 1 天 · 10 月 3 日 周六", 2: "第 2 天 · 10 月 4 日 周日", 3: "第 3 天 · 10 月 5 日 周一（工作日）",
                   4: "10 月 6 日 周二凌晨"})}
VID = sys.argv[1] if len(sys.argv) > 1 else "v2"
FOLDER, RUNMOD, LABEL, NOTE, DAY = EXP[VID]
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / FOLDER))
import replay as R
import world as W
RUN = importlib.import_module(RUNMOD)

RES = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / FOLDER / "results"
ACT = {"continue": "继续", "eat": "吃", "cook": "做饭", "order": "点外卖", "eat_out": "出去吃", "grocery": "去买菜",
       "exercise": "锻炼", "unpack": "拆行李", "rest": "空闲", "nap": "小睡", "go": "去", "invite": "邀请",
       "sleep": "睡觉", "help": "帮忙"}
KIND = {"rest": "空闲", "unpack": "拆行李", "eat": "吃饭", "cook": "做饭", "exercise": "锻炼", "busy": "按日程",
        "grocery": "买菜", "walk": "散步", "watch": "看电视", "help": "帮忙拆行李", "sleep": "睡觉"}
PLAN = {"free time": "空闲", "eat": "吃饭", "cook": "做饭", "order food": "点外卖", "eat out": "出去吃",
        "grocery shopping": "买菜", "exercise": "锻炼", "unpack": "拆行李", "nap": "小睡", "go out": "出门",
        "invite": "邀请", "go to bed": "睡觉", "other": "其他", "fixed": "日程", "agreed": "约好"}
GIVING = {"generosity": {"high": "大方", "low": "小气"}, "scorekeeping": {"high": "记账", "low": "不记账"}}
LETTER = {"I": "I 内向", "E": "E 外向", "J": "J 计划", "P": "P 随性"}
MINOR_ALSO = ("drink", "use the bathroom")
ZH = {}  # v2 and the couple pilot are shown in the models' own English (user, 2026-10-11); tr() leaves text as is
MISSING = set()


def tr(text):
    if not text:
        return text
    if text not in ZH:
        MISSING.add(text)
    return ZH.get(text, text)


def place(name, loc):
    if loc is None:
        return "还没到"
    if loc == "common":
        return "厨房/客厅"
    if loc == "out":
        return "外出"
    return "自己房间" if loc == f"{name}'s room" else loc.replace("'s room", " 的房间")


def build(name, sim):
    sim, n, total = R.replay(RES / name / "llm_calls.jsonl", sim)
    a, b = sim.p
    loc, act, items, texted = {a: None, b: None}, {a: "", b: ""}, [], []

    def add(**kw):
        kw["s"] = [place(a, loc[a]), act[a], place(b, loc[b]), act[b], loc[a] == loc[b] and loc[a] not in (None, "out")]
        items.append(kw)
        return kw

    last_text = {}
    for e in sim.events:
        t, who, d = e["type"], e.get("who"), {"day": e["day"], "time": e["time"]}
        if t == "arrive":
            loc[who] = "common"
        elif t == "move":
            loc[who] = e["to"]
        elif t == "start":
            what = e["what"]
            act[who] = KIND.get(e["kind"], e["kind"]) + ("" if what in ("unpack", "nap", "sleep") else f" · {tr(what)}")
        elif t == "sleep":
            act[who] = "睡觉" if e.get("night") else "小睡"
        elif t in ("wake", "nap_end"):
            act[who] = ""
        if t == "arrive":
            add(k="sys", text=f"{who} 到了公寓", **d)
        elif t == "decision":
            if e["thought"]:
                add(k="think", who=who, src="想法", text=tr(e["thought"]), en=e["thought"], **d)
            also = e["also"] if e["also"] and e["also"] != "none" else ""
            add(k="act", who=who, a=ACT.get(e["action"], e["action"]), d=tr(e["detail"]), d_en=e["detail"],
                also=tr(also), minor_also=also.startswith(MINOR_ALSO), **d)
        elif t == "utterance":
            if e["inner"]:
                add(k="think", who=who, src="读到短信后" if e["kind"] == "text" else "对话中", text=tr(e["inner"]),
                    en=e["inner"], **d)
            if e["kind"] == "text":
                if e["say"]:
                    texted.append((who, e["say"]))
                    last_text[who] = add(k="text", who=who, to=e["to"], text=tr(e["say"]), en=e["say"], **d)
                else:
                    add(k="act", who=who, a="没回短信", d="", also="", minor_also=False, **d)
            else:
                pause = e.get("pause") or 0
                note = "停顿了很久才说" if pause >= 10 else "停顿了一下" if pause >= 3 else ""
                if e["kind"] == "parting":
                    note = "边走边说"
                add(k="say", who=who, to=e["to"], text=tr(e["say"]), en=e["say"],
                    note=note if e["say"] else "没说话", **d)
        elif t == "reply_in" and who in last_text:
            last_text[who]["delay"] = e["minutes"]
        elif t == "conversation":
            add(k="sys", text=f"这段对话 {e['lines']} 句，约 {e['seconds']} 秒", minor=True, **d)
        elif t in ("unheard", "unanswered", "unsaid"):
            note = {"unheard": "没人听到", "unanswered": "对方正好走开了", "unsaid": "没来得及说，对方先开口了"}[t]
            add(k="say", who=who, to="", text=tr(e["say"]), en=e["say"], note=note, **d)
        elif t == "closing":
            if e["inner"]:
                add(k="think", who=who, src="对话结束后", text=tr(e["inner"]), en=e["inner"], **d)
            add(k="rate", who=who, src="对话结束", v={"好感": e["liking"], "心动": e["romantic"], "心情变化": e["mood"]}, **d)
        elif t == "rating" and e["sample"] == 0:
            add(k="rate", who=who, src="这句之后", v={"好感": e["liking"], "心动": e["romantic"]}, **d)
        elif t == "message":
            if (who, e["text"]) in texted:
                texted.remove((who, e["text"]))
            else:
                last_text[who] = add(k="text", who=who, to=e["to"], text=tr(e["text"]), en=e["text"], **d)
        elif t == "message_family":
            add(k="fam", who=who, dir="out", to=tr(e["to"]), text=tr(e["text"]), en=e["text"], **d)
        elif t == "family":
            add(k="fam", who=who, dir="in", to="", text=tr(e.get("text", "")), en=e.get("text", ""), **d)
            if e.get("inner"):
                add(k="think", who=who, src="接电话时", text=tr(e["inner"]), en=e["inner"], **d)
            if e.get("say"):
                add(k="say", who=who, to="家人", text=tr(e["say"]), en=e["say"], note="电话里", **d)
        elif t == "nightly":
            en = "\n".join(e["thoughts"] + [f"About {sim.p[who].other}: {e['about']}"] * bool(e["about"])
                           + [f"Status: {e['status']}"] * bool(e["status"]))
            zh = "\n".join([tr(x) for x in e["thoughts"]] + [f"关于 {sim.p[who].other}：{tr(e['about'])}"] * bool(e["about"])
                           + [f"现状：{tr(e['status'])}"] * bool(e["status"]))
            add(k="think", who=who, src="睡前", text=zh, en=en, **d)
            add(k="sys", text=f"{who} 定了 {e['alarm']} 的闹钟" if e.get("alarm") else f"{who} 没定闹钟，大约 {e['wake']} 自然醒", **d)
        elif t == "survey" and e["admin"] == 0:
            add(k="rate", who=who, src="睡前问卷", v={"好感": e["liking"], "心动": e["romantic"], "信任": e["trust"],
                                                    "自在": e["comfort"], "心情": e["mood"],
                                                    "关系满意": e.get("satisfaction"), "烦对方": e.get("annoyed")},
                note=tr(e["impression"]),
                en=e["impression"], **d)
        elif t == "reflection":
            ins = list(dict.fromkeys(e["insights"]))
            if ins:
                add(k="think", who=who, src="反思", text="\n".join(tr(x) for x in ins), en="\n".join(ins), **d)
        elif t == "plan":
            rows = [{"t": f"{x[0]}-{x[1]}", "a": PLAN.get(x[2], x[2]), "d": tr(x[3]) if x[3] else "",
                     "k": x[4] if x[4] != "own" else ""} for x in e["items"]]
            add(k="plan", who=who, today=tr(e["today"]), en=e["today"], revise=e["revise"], rows=rows, **d)
        elif t == "plan_item":
            add(k="act", who=who, a="按计划" if e["kept"] else "没按计划", d=tr(e["label"]), also="", minor_also=False,
                minor=True, **d)
        elif t == "decompose":
            add(k="act", who=who, a="细分步骤", d=" → ".join(tr(x) for x, _ in e["steps"]), also="", minor_also=False,
                minor=True, **d)
        elif t == "sleep":
            alarm = f"（闹钟 {e['alarm']}）" if e.get("alarm") else ""
            add(k="sys", text=f"{who} {'去睡了' if e.get('night') else '去小睡'}{alarm}", **d)
        elif t == "nap_end":
            add(k="sys", text=f"{who} 小睡醒了（{e['slept_hours']:.1f} 小时{'，闹钟叫醒' if e['alarm'] else ''}）", **d)
        elif t == "wake":
            why = "；".join(tr(c) for c in e["causes"])
            add(k="sys", text=f"{who} {'被闹钟叫醒' if e.get('alarm') else '醒了'} · 睡了 {e['slept_hours']:.1f} 小时 · "
                              f"睡眠质量 {e['sleep_quality']:.0f}/100" + (f"（{why}）" if why else ""), **d)
        elif t == "fell_asleep":
            add(k="sys", text=f"{who} 实在撑不住，睡着了", **d)
        elif t == "up_all_night":
            add(k="sys", text=f"{who} 熬了个通宵，天亮才去睡", **d)
        elif t == "night_wakeup":
            add(k="sys", text=f"{who} 夜里醒了一次", minor=True, **d)
        elif t == "delivery":
            add(k="sys", text=f"{who} 点的外卖到了：{tr(e['dish'])}", **d)
        elif t == "eat":
            taste = {"good": " · 觉得好吃", "bad": " · 觉得难吃"}.get(e["verdict"], "")
            add(k="act", who=who, a="吃完了", d=tr(e["dish"]) + taste, also="", minor_also=False, **d)
        elif t == "joint":
            add(k="sys", text=f"两人一起：{tr(e['what'])}", strong=True, **d)
        elif t == "reply":
            ans = {True: "接受了邀请", False: "拒绝了邀请", None: "没回应邀请"}[e["accepted"]]
            add(k="act", who=who, a=ans, d="", also="", minor_also=False, **d)
        elif t == "plan_missed":
            add(k="sys", text=f"约好的事没成：{tr(e['label'])}（{tr(e['why'])}）", **d)
        elif t == "start" and e["kind"] == "busy":
            add(k="act", who=who, a="按日程", d=tr(e["what"]), also="", minor_also=False, **d)
        elif t == "broke_schedule":
            add(k="sys", text=f"{who} 中断了日程：{tr(e['what'])}", minor=True, **d)
        elif t == "block_skipped":
            why = "，事情开始时还在睡" if e.get("why") == "asleep when it started" else ""
            add(k="sys", text=f"{who} 错过了日程：{tr(e['what'])}{why}", **d)
        elif t == "couple_act":
            what = {"bring_up": "提出不满", "apologize": "道歉", "affection": "表达亲昵", "end_relationship": "提分手",
                    "get_back_together": "提议复合"}[e["act"]]
            add(k="act", who=who, a=what, d=f"（心情 {e['mood']:.0f}、精力 {e['energy']:.0f}、饥饿 {e['hunger']:.0f}、"
                                         f"困意 {e['sleepiness']:.0f}）" + ("" if e["together"] else " · 发短信"),
                also="", minor_also=False, **d)
        elif t == "breakup":
            add(k="sys", text=f"{who} 提出分手，两人分开了", strong=True, **d)
        elif t == "reunited":
            add(k="sys", text=f"两人和好，重新在一起了（{e['asked']} 提出的）", strong=True, **d)
        elif t == "repeat_message":
            add(k="sys", text=f"{who} 想再发一遍同样的短信，没有发出去", minor=True, **d)
        elif t == "repeat_invite":
            add(k="sys", text=f"{who} 想重复邀请同一件事，没有发出去", minor=True, **d)
    last = sim.events[-1] if sim.events else {"day": 1, "time": "--"}
    pair, _, seed = name.rpartition("_")
    tags = {p.name: (["无人格文本"] if sim.control else [LETTER[c] for c in W.LETTERS[p.name]]
                     + [GIVING[ax][pole] for ax, pole in p.giving.items()]) for p in sim.p.values()}
    return {"id": name, "people": [a, b], "control": sim.control, "tags": tags,
            "label": "对照（无人格）" if sim.control else f"种子 {seed[1:]}",
            "upto": f"第 {last['day']} 天 {last['time']}" if sim.events else "还没开始", "calls": n,
            "stats": {"说话": sum(1 for e in sim.events if e["type"] == "utterance" and e["say"] and e["kind"] != "text"),
                      "短信": sum(e["type"] == "message" for e in sim.events),
                      "一起做事": sum(e["type"] == "joint" for e in sim.events)},
            "items": items}


runs = [build(name, sim) for name, sim in RUN.jobs("sims")]
data = {"id": VID, "label": LABEL, "note": NOTE, "days": DAY, "runs": runs,
        "default": max(runs, key=lambda r: r["stats"]["说话"] + r["stats"]["短信"])["id"],
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "done": (RES / "sims.DONE").exists(), "zh": False}
(HERE / f"data_{VID}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
(HERE / f"need_{VID}.json").write_text(json.dumps(sorted(MISSING), ensure_ascii=False, indent=0))
print(f"{VID}:", ", ".join(f"{r['id']} {len(r['items'])} ({r['upto']})" for r in runs), "| untranslated", len(MISSING),
      sum(map(len, MISSING)), "chars")
