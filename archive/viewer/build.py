"""v1 runs (replayed read-only from their logs) -> data_v1.json for page.py."""
import datetime, json, sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "/scratch/bbmr/zwang60/w2v_video/CSE587/project/duo_pilot")
import replay as R
import run_duo

RES = Path("/scratch/bbmr/zwang60/w2v_video/CSE587/project/duo_pilot/results")

LETTERS = {"Ethan": "IJ", "Owen": "EJ", "Megan": "IJ", "Claire": "IP"}
ACT = {"continue": "继续", "eat": "吃", "cook": "做饭", "order": "点外卖", "eat_out": "出去吃", "grocery": "去买菜",
       "exercise": "锻炼", "unpack": "拆行李", "rest": "空闲", "nap": "小睡", "go": "去", "invite": "邀请",
       "sleep": "睡觉", "help": "帮忙"}
KIND = {"rest": "空闲", "unpack": "拆行李", "eat": "吃饭", "cook": "做饭", "exercise": "锻炼", "nap": "小睡",
        "busy": "按日程", "grocery": "买菜", "walk": "散步", "watch": "看电视", "help": "帮忙拆行李", "sleep": "睡觉"}
MINOR_ALSO = ("drink", "use the bathroom")
DAY = {1: "第 1 天 · 9 月 5 日 周六", 2: "第 2 天 · 9 月 6 日 周日"}
ZH_FILE = HERE / "zh.json"  # English -> Chinese for every model text and program phrase shown (reading aid only)
ZH = json.loads(ZH_FILE.read_text()) if ZH_FILE.exists() else {}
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
    a, b = sim.p  # names in pair order
    loc = {a: None, b: None}
    act = {a: "", b: ""}
    items = []
    texted = []  # (who, text) of thread replies already shown when written; their delivery is not shown again

    def add(**kw):
        kw["s"] = [place(a, loc[a]), act[a], place(b, loc[b]), act[b], loc[a] == loc[b] and loc[a] not in (None, "out")]
        items.append(kw)

    for e in sim.events:
        t, who, d = e["type"], e.get("who"), {"day": e["day"], "time": e["time"]}
        # state first, so an item shows where everyone is once it has happened
        if t == "arrive":
            loc[who] = "common"
        elif t == "move":
            loc[who] = e["to"]
        elif t == "start":
            what = e["what"]
            act[who] = KIND.get(e["kind"], e["kind"]) + ("" if what in ("unpack", "nap", "sleep") else f" · {tr(what)}")
        elif t == "sleep":
            act[who] = "睡觉"
        elif t == "wake":
            act[who] = ""
        # feed items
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
                    add(k="text", who=who, to=e["to"], text=tr(e["say"]), en=e["say"], **d)
                else:
                    add(k="act", who=who, a="没回短信", d="", also="", minor_also=False, **d)
            else:
                add(k="say", who=who, to=e["to"], text=tr(e["say"]), en=e["say"], note="" if e["say"] else "没说话", **d)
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
                add(k="text", who=who, to=e["to"], text=tr(e["text"]), en=e["text"], **d)
        elif t == "message_family":
            add(k="fam", who=who, dir="out", to=tr(e["to"]), text=tr(e["text"]), en=e["text"], **d)
        elif t == "family":
            add(k="fam", who=who, dir="in", to="", text=tr(e["text"]), en=e["text"], **d)
        elif t == "reflection":
            add(k="think", who=who, src="睡前反思", text=tr(e["text"]), en=e["text"], **d)
        elif t == "survey" and e["admin"] == 0:
            add(k="rate", who=who, src="睡前问卷", v={"好感": e["liking"], "心动": e["romantic"], "信任": e["trust"],
                                                    "自在": e["comfort"], "心情": e["mood"]}, note=tr(e["impression"]),
                en=e["impression"], **d)
        elif t == "sleep":
            add(k="sys", text=f"{who} 去睡了", **d)
        elif t == "wake":
            why = "；".join(tr(c) for c in e["causes"])
            add(k="sys", text=f"{who} 醒了 · 睡眠质量 {e['sleep_quality']:.0f}/100" + (f"（{why}）" if why else ""), **d)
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
            add(k="sys", text=f"{who} 跳过了日程：{tr(e['what'])}", minor=True, **d)
    said = sum(1 for e in sim.events if e["type"] == "utterance" and e["say"])
    last = sim.events[-1]
    pair, _, seed = name.rpartition("_")
    tag = {"I": "I 内向", "E": "E 外向", "J": "J 计划", "P": "P 随性"}
    return {"id": name, "people": [a, b], "control": sim.control,
            "tags": {p: ["无人格文本"] if sim.control else [tag[c] for c in LETTERS[p]] for p in (a, b)},
            "label": "对照（无人格）" if sim.control else f"种子 {seed[1:]}",
            "upto": f"第 {last['day']} 天 {last['time']}", "calls": n,
            "stats": {"说话": said, "短信": sum(e["type"] == "message" for e in sim.events),
                      "一起做事": sum(e["type"] == "joint" for e in sim.events)},
            "items": items}


runs = [build(name, sim) for name, sim in run_duo.jobs("sims")]
data = {"id": "v1", "label": "v1", "note": "30 分钟一步，两天", "days": DAY, "runs": runs, "default": "owen_megan_s3",
        "generated": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), "done": (RES / "sims.DONE").exists(), "zh": True}
(HERE / "data_v1.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
(HERE / "need_v1.json").write_text(json.dumps(sorted(MISSING), ensure_ascii=False, indent=0))
print("v1:", ", ".join(f"{r['id']} {len(r['items'])}" for r in runs), "| untranslated", len(MISSING))
