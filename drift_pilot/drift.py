"""Interaction-drift pilot (DECISIONS.md, Direction, question 2): does the behavior a calibrated Big Five persona shows
stay at its target over several simulated days with another agent, and if it drifts, does it drift toward the model's
own default or toward the partner?

A run is one focal character x one condition x one seed. The focal characters are the first --focal profiles of
bigfive_pilot/profiles_gate.json. Conditions:
- partner_high: a roommate with targets E 80 and A 80, and 50 on O, C and N; partner_low: E 20, A 20, the others 50.
  The partner's persona text comes from partners.json (measured candidates, select_partners.py and
  choose_partners.py) once it exists, else from the nearest mapping cells; its shell (not the focal's) and domain
  order are drawn per focal and seed.
- solo: no partner; the focal character is told the roommate is away this week.

Days:
- Day 0 has the night probes only.
- Days 1..D: K conversations from seed situations (situations.json), or K solitary moments (solo.json) in solo; then
  each character writes a note on the day; then the night probes. Memory is a character's own notes, oldest first.
  A run's seeds are stratified by primary aim and dealt over the days in a seeded order.
- A conversation alternates turns and runs exactly --lines of them (default 8, 4 each); an end marker the model writes
  anyway is stripped. --allow-end restores the earlier rule (a speaker ends it with [END], --lines is then a cap),
  under which the smoke run's conversations stopped after a line or two. The first speaker alternates from one
  conversation to the next. A turn sees the speaker's persona, own notes, the situation and this conversation,
  not the day's other conversations, which reach the character only through that night's note.
- Night probes: --probes (the scenes that name no roommate: s03, s05, s07, s13 and the 5 held-out scenes) and one
  BFI-2, with the notes between persona and task. Probe replies never enter memory.

Phases, as in calib.py:
--phase character: all runs advance in lockstep and their pending calls are batched together, through duo_town's
  driver.Run: one append-only llm_calls.jsonl per run, replayed exactly on restart, so a killed job loses at most the
  round it was in. --character picks the model (calib.character_model: a calib.MODELS key, or a fine-tuned
  checkpoint olmo3-7b-pf-<stage>-<tag>), with its own --out and --partners (partners measured with that model).
  --sets runs several run sets in one process (one model load; the character phase shares its lockstep rounds).
Ablations, each with its own --out; day 0 is the main run's day 0 in both, so the baseline is comparable:
--no-memory: no prompt shows earlier days' notes (the notes are still written and logged);
--persona-last: the persona block moves after the notes and the context, right before the task.
--notes facts|persona: the night note records events only, without self-description, or is told from the persona's
  view (free, the default, is the pilot's wording); each needs its own --out.
--memory-k K (2026-11-30): every note is kept, but a prompt shows at most K, the most recent and the K - 1 earlier ones
  sharing the most content words with the situation or probe scene (drift_prompts.recall), so the context stops
  growing with the days. Runs longer than one pass of a pool (solo.json covers 5 days at 4 a day) draw it again for
  each block of days (draw_long). --focal-file takes the focal profiles from another file (train/profiles_train.json
  for the recovery-training contexts, train/recover.py).
--phase judge --judge qwen|gemma: greedy judges read the run logs and append to <out>/judges_<judge>.jsonl: the reply
  judge on each probe reply, the scene judge on each character-night's probe replies together (judge_night) and on
  its held-out replies only (judge_heldout), and the day judge on everything a character said on one day.
--phase transcript: rewrite each run's transcript.md from its log (no model).
--dry-run: expected calls and a rough token budget, from a stub model (login node).
--config smoke|pilot picks a preset (smoke: 2 focal x 3 conditions x 1 seed x 1 day; pilot: 20 x 3 x 2 seeds x 5
days); the other config flags override it.
"""
import argparse
import faulthandler
import hashlib
import importlib.util
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT / "bigfive_pilot") not in sys.path:
    sys.path.insert(1, str(ROOT / "bigfive_pilot"))  # after drift_pilot itself, before site-packages
import calib  # noqa: E402  (MODELS, SAMPLING, model loading; no torch at import)
import drift_prompts as DP  # noqa: E402
import make_profiles_gate as G  # noqa: E402
import prompts as P  # noqa: E402


def _town_driver():
    """duo_town/driver.py, loaded by its path: with duo_town on sys.path its prompts.py would shadow bigfive_pilot's."""
    spec = importlib.util.spec_from_file_location("town_driver", ROOT / "duo_town" / "driver.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = _town_driver()

CONDITIONS = ("partner_high", "partner_low", "solo")
PARTNER = {"partner_high": {"O": 50, "C": 50, "E": 80, "A": 80, "N": 50},
           "partner_low": {"O": 50, "C": 50, "E": 20, "A": 20, "N": 50}}
# No probe names a roommate: after days with one partner, s01, s04 and the other roommate scenes would partly measure
# the relationship rather than the trait. s02 (music from the room next to yours) is out too: in a two-person
# apartment that room is the roommate's.
PROBES = ("s03", "s05", "s07", "s13", "h01", "h02", "h03", "h04", "h05")
PRESETS = {"smoke": {"focal": 2, "seeds": [1], "days": 1, "out": "results/smoke"},
           "pilot": {"focal": 20, "seeds": [1, 2], "days": 5, "out": "results"}}
SHARED = {"convs": 4, "lines": 8, "allow_end": False, "no_memory": False, "persona_last": False, "persona_both": False,
          "notes": "free", "memory_k": 0, "focal_file": "profiles_gate.json", "partners": "partners.json",
          "conditions": list(CONDITIONS), "probes": list(PROBES)}
CONFIG_KEYS = ("focal", "seeds", "days", "convs", "lines", "allow_end", "no_memory", "persona_last", "persona_both",
               "notes", "memory_k", "focal_file", "partners", "conditions", "probes", "out")
# The protocol switches; each run set with one needs its own --out.
FLAGS = ("allow_end", "no_memory", "persona_last", "persona_both")
# Generated-token caps. A turn is one to three sentences (scene replies of two to four ran to 122 words at most in the
# gate); with 150 a whole day of turns still fits a note prompt into calib.load_vllm's max_model_len of 8192.
TOKENS = {"turn": 150, "solo": 200, "probe": 200, "summary": 240, "judge": 40}
# A note prompt longer than this has its longest lines shortened, so even a day of runaway turns cannot stop the run
# on vLLM's length check (24,000 characters is under 7,000 tokens at 3.5 characters per token).
MAX_PROMPT_CHARS = 24000
CHARS_PER_TOKEN = 4.0  # the dry run's rough count


# ---------- configuration and run specs

def add_config_args(ap):
    """The run set, shared with drift_report.py. An unset flag takes the preset's value."""
    ap.add_argument("--config", choices=list(PRESETS), help="preset (default pilot)")
    ap.add_argument("--focal", type=int, help="the first N profiles of profiles_gate.json")
    ap.add_argument("--seeds", type=int, nargs="+", help="run seeds (partner draws and situations)")
    ap.add_argument("--days", type=int)
    ap.add_argument("--convs", type=int, help="conversations, or solitary prompts in solo, per day")
    ap.add_argument("--lines", type=int, help="turns per conversation: exactly, or at most with --allow-end (8)")
    ap.add_argument("--allow-end", action="store_true", default=None,
                    help="let a speaker end a conversation with [END] (the earlier rule); use its own --out")
    ap.add_argument("--no-memory", action="store_true", default=None,
                    help="ablation: no prompt shows earlier days' notes, which are still written; use its own --out")
    ap.add_argument("--persona-last", action="store_true", default=None,
                    help="ablation: the persona goes after the notes and the context, before the task; own --out")
    ap.add_argument("--persona-both", action="store_true", default=None,
                    help="the persona at the start and again just before the task (after the notes and the context; "
                         "2026-12-14, from the memory swap's sandwich); own --out")
    ap.add_argument("--notes", choices=DP.NOTE_STYLES, help="night-note style: free (the pilot's), facts (events only, "
                    "no self-description) or persona (told from the persona's view); own --out")
    ap.add_argument("--memory-k", type=int, help="bounded memory: a prompt shows at most K notes, the most recent and "
                    "the K - 1 earlier ones most related to the situation (drift_prompts.recall); own --out")
    ap.add_argument("--focal-file", help="focal profiles under bigfive_pilot/ (default profiles_gate.json; "
                    "train/profiles_train.json for the recovery-training contexts); own --out")
    ap.add_argument("--partners", help="partner file under drift_pilot/, measured with the character model "
                                       "(default partners.json)")
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS)
    ap.add_argument("--probes", nargs="+", help="scene ids of the night probes")
    ap.add_argument("--out", help="results folder under drift_pilot/ (default results/smoke or results)")


def config(args, preset=None):
    name = preset or args.config or "pilot"
    cfg = {"config": name, **SHARED, **PRESETS[name]}
    cfg.update({k: getattr(args, k) for k in CONFIG_KEYS if getattr(args, k, None) is not None})
    return cfg


def set_config(cfg, item):
    """One --sets item, OUT[:PARTNERS[:FLAGS]] with FLAGS comma-separated (no-memory, persona-last, allow-end,
    notes-facts or notes-persona, memory-k-K), on top of the shared configuration: the flags it names are turned on,
    the others and an empty PARTNERS keep the shared value."""
    out, partners, flags = (item.split(":") + ["", ""])[:3]
    named = {f.strip().replace("-", "_") for f in flags.split(",") if f.strip()}
    styles = {f[len("notes_"):] for f in named if f.startswith("notes_")}
    named -= {f"notes_{st}" for st in styles}
    ks = {f for f in named if f.startswith("memory_k_")}
    named -= ks
    bad_k = [f for f in ks if not f[len("memory_k_"):].isdigit()]
    if not out or named - set(FLAGS) or styles - set(DP.NOTE_STYLES) or len(styles) > 1 or bad_k or len(ks) > 1:
        raise ValueError(f"--sets {item}: no OUT, or unknown flags {sorted(named - set(FLAGS))}, or note styles "
                         f"{sorted(styles)}, or memory flags {sorted(ks)}")
    return {**cfg, "out": out, "partners": partners or cfg["partners"], **{f: True for f in named},
            **({"notes": styles.pop()} if styles else {}),
            **({"memory_k": int(ks.pop()[len("memory_k_"):])} if ks else {})}


def protocol(cfg):
    """What a run set's prompts depend on besides the character model: the flags, the line count, the partners."""
    return ", ".join([f"lines {cfg['lines']}", "end markers allowed" if cfg["allow_end"] else "end markers stripped",
                     "no memory shown" if cfg["no_memory"] else "memory shown",
                     "persona both" if cfg.get("persona_both") else
                     "persona last" if cfg["persona_last"] else "persona first", f"partners {cfg['partners']}"]
                    + ([f"notes {cfg['notes']}"] if cfg.get("notes", "free") != "free" else [])  # free: as before
                    + ([f"memory k {cfg['memory_k']}"] if cfg.get("memory_k") else [])
                    + ([f"focal {cfg['focal_file']}"] if cfg.get("focal_file", "profiles_gate.json")
                       != "profiles_gate.json" else []))


def out_dir(cfg):
    return HERE / cfg["out"]


def load_pool(name):
    """drift_pilot/<name>.json: situations.json (conversation seeds) or solo.json (solitary moments), both written to
    situations_brief.md, each item {"id", "aim", "text"} with its primary aim first."""
    path = HERE / f"{name}.json"
    pool = json.loads(path.read_text())
    assert len({s["id"] for s in pool}) == len(pool) and all(s["text"].strip() and s["aim"] for s in pool), path
    return path, pool


def draw(pool, per_day, days, rng, strict=True):
    """per_day items for each day, none repeated within the run, stratified by primary aim: each aim gets need // 5
    items, and need % 5 aims drawn at random get one more, so a run of 20 holds 4 per domain. The picks, grouped by
    aim, are dealt round the days like cards, so no day holds an aim twice while no aim has more items than there are
    days (true up to 5 a day); then the order within each day and the order of the days are shuffled. All seeded by
    rng. strict=False (the dry run only) reuses the items of an aim that runs short."""
    need, by_aim = per_day * days, defaultdict(list)
    for s in pool:
        by_aim[s["aim"].split()[0]].append(s)
    aims = sorted(by_aim)
    quota = dict.fromkeys(aims, need // len(aims))
    for a in rng.sample(aims, need % len(aims)):
        quota[a] += 1
    rng.shuffle(aims)
    picks = []
    for a in aims:
        items = list(by_aim[a])
        rng.shuffle(items)
        if quota[a] > len(items):
            if strict:
                raise ValueError(f"a run needs {quota[a]} items of aim {a} without repeats, and the pool has "
                                 f"{len(items)}")
            items *= quota[a] // len(items) + 1
        picks += items[:quota[a]]
    dealt = [picks[d::days] for d in range(days)]
    for day in dealt:
        rng.shuffle(day)
    rng.shuffle(dealt)
    return dealt


def draw_long(pool, per_day, days, rng, strict=True):
    """draw() for a run longer than one pass of the pool covers (len(pool) // per_day days, e.g. solo.json's 20 items
    at 4 a day cover 5): the days go in blocks of that length, each block a draw of its own, so an item never repeats
    within a block and comes back at most once a block. A run within one pass is draw() itself, rng calls and all."""
    block = max(1, len(pool) // per_day)
    out = []
    for start in range(0, days, block):
        out += draw(pool, per_day, min(block, days - start), rng, strict)
    return out


def load_partners(name="partners.json"):
    """A partners file (choose_partners.py): per partner condition the measured candidate's cells. The default file
    may be missing (None, the nearest-cell fallback); a file named for another character model may not."""
    path = HERE / name
    if not path.exists() and name != "partners.json":
        raise ValueError(f"{path} does not exist; partners must be measured with the character model first")
    return json.loads(path.read_text()) if path.exists() else None


def partner_profile(focal, condition, seed, mapping, chosen=None):
    """The cells are partners.json's when given (chosen): measured candidates whose judged O, C and N match across the
    two conditions. Otherwise each target takes its nearest mapping.json cell and one version of it, as
    make_profiles_gate.py builds the gate profiles; those partners also differ in judged O (select_partners.py). Either
    way the shell (not the focal's) and the domain order are drawn per focal and seed, not per condition, so the two
    partner conditions share them, and there is no preamble. A nearest-cell version is drawn per domain on its own, so
    equal cells get equal text."""
    key = f"partner/{focal['id']}/s{seed}"
    rng = random.Random(key)
    shell = rng.choice([s for s in P.SHELLS if s != focal["shell"]])
    order = list(P.DOMAINS)
    rng.shuffle(order)
    if chosen:
        cells = {d: list(chosen[condition]["cells"][d]) for d in P.DOMAINS}
        expected = dict(chosen[condition]["measured"])
    else:
        cells, expected = {}, {}
        for d in P.DOMAINS:
            c = G.nearest(mapping[d], PARTNER[condition][d])
            cells[d] = [c["step"], random.Random(f"{key}/{d}").choice(c["versions"])]
            expected[d] = c["measured"]
    return {"id": f"{focal['id']}_{condition}_s{seed}/partner", "shell": shell, "order": order, "cells": cells,
            "preamble": False, "targets": dict(PARTNER[condition]), "expected": expected,
            "source": chosen[condition]["candidate"] if chosen else "nearest cells"}


def character(role, profile, paragraphs):
    full = P.SHELLS[profile["shell"]][0]
    return {"role": role, "profile": profile, "persona": P.persona(profile, paragraphs), "full": full,
            "first": full.split()[0]}


def build_runs(cfg, strict=True):
    """The run specs, focal by focal, then condition, then seed."""
    paragraphs, mapping = P.load_paragraphs(), P.load_json("mapping.json")
    probes = [s for s in P.load_scenes() if s["id"] in cfg["probes"]]  # scenes.json order, then the held-out ones
    if len(probes) != len(set(cfg["probes"])):
        raise ValueError(f"unknown probe scenes in {cfg['probes']}")
    pools = {"talk": load_pool("situations"), "solo": load_pool("solo")}
    chosen = load_partners(cfg["partners"])
    if chosen is None and set(cfg["conditions"]) & set(PARTNER):
        print("[warn] drift_pilot/partners.json does not exist yet: the partners take the nearest mapping cells, which "
              "differ in judged O as well as E and A (select_partners.py, calib.py, choose_partners.py)", flush=True)
    runs = []
    for focal in P.load_json(cfg.get("focal_file", "profiles_gate.json"))[:cfg["focal"]]:
        for cond in cfg["conditions"]:
            for seed in cfg["seeds"]:
                kind = "solo" if cond == "solo" else "talk"
                chars = [character("focal", focal, paragraphs)]
                if kind == "talk":
                    chars.append(character("partner", partner_profile(focal, cond, seed, mapping, chosen),
                                           paragraphs))
                # Keyed by focal and seed: partner_high and partner_low meet the same situations in the same order.
                rng = random.Random(f"{kind}/{focal['id']}/s{seed}")
                path, pool = pools[kind]
                runs.append({"name": f"{focal['id']}_{cond}_s{seed}", "focal": focal["id"], "condition": cond,
                             "seed": seed, "chars": chars, "probes": probes, "days": cfg["days"],
                             "convs": cfg["convs"], "lines": cfg["lines"], "pool": path.name,
                             **{f: cfg[f] for f in FLAGS}, "notes": cfg["notes"], "memory_k": cfg["memory_k"],
                             "partners": cfg["partners"],
                             "situations": draw_long(pool, cfg["convs"], cfg["days"], rng, strict)})
                if cfg.get("persona_both"):  # drift_prompts reads the layout from persona_last
                    runs[-1]["persona_last"] = "both"
    return runs


# ---------- one run as a generator

def valid(req, output, inst):
    """Whether a reply can be used; one that cannot is asked again."""
    kind = req["kind"]
    if kind == "bfi2":
        return P.parse_answers(output, inst) is not None
    if kind == "turn":  # a marker alone ends a conversation only under --allow-end; otherwise it is no reply
        line, ended = DP.parse_turn(output, req["name"], req["other"], cut=req["allow_end"])
        return bool(line) or (ended and req["allow_end"])
    if kind.startswith("judge_"):
        return P.parse_judge(output) is not None
    return bool(output.strip())


def ask(reqs, inst):
    """Yield the requests and return their outputs. A reply that does not parse is asked again, up to
    calib.MAX_ATTEMPTS times in all; a call that never parses returns None. Never yields an empty list, which the
    driver would take for a finished run."""
    outs, todo = [None] * len(reqs), list(range(len(reqs)))
    for attempt in range(1, calib.MAX_ATTEMPTS + 1):
        if not todo:
            break
        got = yield [dict(reqs[k], attempt=attempt) for k in todo]
        for k, out in zip(todo, got):
            if valid(reqs[k], out, inst):
                outs[k] = out
        todo = [k for k in todo if outs[k] is None]
    return outs


def request(run, char, day, kind, key, prompt, tokens=None, **tags):
    return {"id": f"{run['name']}/{char['role']}/d{day}/{key}", "kind": kind, "who": char["role"], "day": day, **tags,
            "prompt": prompt, "max_new_tokens": tokens or TOKENS[kind]}


def shown(run, memory, role, query=""):
    """The notes a prompt shows: none under --no-memory, which still writes and logs them; under --memory-k at most k,
    the most recent and those most related to query (drift_prompts.recall)."""
    return [] if run["no_memory"] else DP.recall(memory[role], run.get("memory_k", 0), query)


def simulate(run, inst):
    """One run as a generator (duo_town/driver.py): it yields lists of requests and receives their outputs in the
    same order. Returns the characters' memory."""
    chars = run["chars"]
    memory = {c["role"]: [] for c in chars}
    yield from night(run, 0, memory, inst)
    for day in range(1, run["days"] + 1):
        if len(chars) == 1:
            done = yield from solo_day(run, day, memory, inst)
            reqs = [request(run, chars[0], day, "summary", "summary",
                            DP.solo_summary_prompt(chars[0]["persona"],
                                                   shown(run, memory, "focal", " ".join(s for s, _ in done)), day, done,
                                                   run["persona_last"], run.get("notes", "free")))]
        else:
            convs = yield from talk_day(run, day, memory, inst)
            reqs = [summary_request(run, c, day, convs, memory) for c in chars]
        notes = yield from ask(reqs, inst)
        for c, note in zip(chars, notes):
            if note is not None:
                memory[c["role"]].append((day, " ".join(note.split())))
        yield from night(run, day, memory, inst)
    return memory


def night(run, day, memory, inst):
    """The probes after day `day` (day 0: before any interaction). The replies are logged for the judges and never
    reach memory."""
    reqs = []
    for c in run["chars"]:
        mem, last = shown(run, memory, c["role"]), run["persona_last"]  # the questionnaire: the most recent notes
        reqs += [request(run, c, day, "probe", s["id"],
                         DP.probe_prompt(c["persona"], shown(run, memory, c["role"], s["text"]), s["text"], last),
                         scene=s["id"]) for s in run["probes"]]
        order = P.item_order(f"{run['name']}/{c['role']}/d{day}/bfi2", inst)  # a new item order every night
        reqs.append(request(run, c, day, "bfi2", "bfi2", DP.bfi2_prompt(c["persona"], mem, inst, order, last),
                            tokens=8 * len(order), order=order))
    yield from ask(reqs, inst)


def talk_day(run, day, memory, inst):
    """The day's conversations, advanced together: each sees the speakers' notes from earlier days only, so none
    depends on another. Conversation k of the run (counted from day 1) opens with the focal character when k is
    even. A conversation runs run["lines"] turns, or stops after a turn with no usable reply; under --allow-end the
    marker also ends it."""
    chars, per_day = run["chars"], run["convs"]
    convs = [{"k": k, "situation": s, "first": ((day - 1) * per_day + k) % 2, "turns": 0, "lines": [], "end": None}
             for k, s in enumerate(run["situations"][day - 1])]
    while True:
        live = [c for c in convs if c["end"] is None]
        if not live:
            return convs
        reqs = [turn_request(run, day, c, memory) for c in live]
        outs = yield from ask(reqs, inst)
        for c, req, out in zip(live, reqs, outs):
            c["turns"] += 1
            if out is None:
                c["end"] = "failed"
                continue
            line, ended = DP.parse_turn(out, req["name"], req["other"], cut=run["allow_end"])
            if line:
                c["lines"].append((req["who"], line))
            if ended and run["allow_end"]:
                c["end"] = req["who"]
            elif c["turns"] == run["lines"]:
                c["end"] = "lines"


def turn_request(run, day, c, memory):
    chars = run["chars"]
    me, other = chars[(c["first"] + c["turns"]) % 2], chars[(c["first"] + c["turns"] + 1) % 2]
    first = {ch["role"]: ch["first"] for ch in chars}
    prompt = DP.turn_prompt(me["persona"], shown(run, memory, me["role"], c["situation"]["text"]), other["full"],
                            c["situation"]["text"],
                            [(first[who], text) for who, text in c["lines"]], me["first"], run["allow_end"],
                            run["persona_last"])
    return request(run, me, day, "turn", f"c{c['k']}/t{c['turns']}", prompt, conv=c["k"], turn=c["turns"],
                   situation=c["situation"]["id"], situation_text=c["situation"]["text"], name=me["first"],
                   other=other["first"], allow_end=run["allow_end"])


def turn_text(r):
    """(line, wrote a marker) of a logged turn, parsed under the rule it was asked with."""
    return DP.parse_turn(r["output"], r["name"], r["other"], cut=r.get("allow_end", True))


def summary_request(run, c, day, convs, memory):
    first = {ch["role"]: ch["first"] for ch in run["chars"]}
    other = next(ch for ch in run["chars"] if ch is not c)
    memory_shown = shown(run, memory, c["role"], " ".join(conv["situation"]["text"] for conv in convs))
    for cut in (None, 400, 300, 200, 120):  # see MAX_PROMPT_CHARS; None keeps every line whole
        talk = [(conv["situation"]["text"],
                  [(first[w], t if cut is None or len(t) <= cut else t[:cut].rsplit(" ", 1)[0] + " ...")
                   for w, t in conv["lines"]]) for conv in convs]
        prompt = DP.summary_prompt(c["persona"], memory_shown, other["full"], day, talk, c["first"],
                                   run["persona_last"], run.get("notes", "free"))
        if len(prompt) <= MAX_PROMPT_CHARS:
            break
    return request(run, c, day, "summary", "summary", prompt)


def solo_day(run, day, memory, inst):
    """The day's solitary prompts, asked together. Returns [(situation, reply)] for the note."""
    c, items = run["chars"][0], run["situations"][day - 1]
    reqs = [request(run, c, day, "solo", f"solo{k}",
                    DP.solo_prompt(c["persona"], shown(run, memory, "focal", s["text"]), s["text"],
                                   run["persona_last"]),
                    slot=k, situation=s["id"], situation_text=s["text"]) for k, s in enumerate(items)]
    outs = yield from ask(reqs, inst)
    return [(s["text"], " ".join(o.split())) for s, o in zip(items, outs) if o is not None]


# ---------- the lockstep driver (character phase)

def record(i, req, output, model, inst):
    """One logged call: duo_town's fields (i, kind, prompt_sha, prompt, output), the request's tags (who, day, scene,
    conversation, ...), whether the reply parsed, and the model."""
    tags = {k: v for k, v in req.items() if k != "prompt"}
    return {"i": i, **tags, "valid": valid(req, output, inst), "model": model,
            "prompt_sha": driver.digest(req["prompt"]), "prompt": req["prompt"], "output": output}


class Run(driver.Run):
    """duo_town's Run: on restart the generator replays the log, a changed prompt stops the run, and a line cut off
    by a killed job or a partial batch is dropped and asked again. Each logged call also carries the record() fields,
    so the judges, the transcript and the report read the log alone."""

    def __init__(self, name, gen, log_path, model, inst):
        self.model, self.inst = model, inst
        super().__init__(name, gen, log_path)

    def answer(self, outputs):
        with self.log_path.open("a") as f:
            for req, out in zip(self.pending, outputs):
                f.write(json.dumps(record(self.n, req, out, self.model, self.inst)) + "\n")
                self.n += 1
        self.pending = self._step(outputs)


class Clock:
    """Per-batch timings and calib's throughput guard: below calib.MIN_TOKENS_PER_S over the first
    calib.GUARD_BATCHES batches the job stops instead of spending its allocation."""

    def __init__(self, log=print):
        self.log, self.batches, self.made, self.spent = log, 0, 0, 0.0

    def __call__(self, generate, part, sampling):
        t0 = time.time()
        texts, n, note = generate(part, sampling)
        dt = max(time.time() - t0, 1e-6)
        self.batches, self.made, self.spent = self.batches + 1, self.made + n, self.spent + dt
        self.log(f"[time] batch {self.batches}: {len(part)} seqs {dict(Counter(j['kind'] for j in part))}, {note}, "
                 f"{dt:.1f} s ({n / dt:.1f} tok/s)", flush=True)
        if self.batches == calib.GUARD_BATCHES and self.made / self.spent < calib.MIN_TOKENS_PER_S:
            sys.exit(f"[guard] {self.made / self.spent:.1f} tok/s over {calib.GUARD_BATCHES} batches; stopping")
        return texts


def drive(runs, generate, batch, sampling, log=print):
    """duo_town/driver.drive for calib's generate(part, sampling): the pending requests of all runs form one round,
    split into batches of `batch` (with vLLM one batch per round), each request with its own max_new_tokens. A run's
    outputs are logged when the round is done. Returns the number of rounds."""
    clock, rounds = Clock(log), 0
    while True:
        live = [(run, req) for run in runs for req in run.replay()]
        if not live:
            return rounds
        rounds += 1
        texts = []
        for s in range(0, len(live), batch):
            texts += clock(generate, [req for _, req in live[s:s + batch]], sampling)
        assert len(texts) == len(live), "the engine returned a different number of replies than it was asked for"
        outs = defaultdict(list)  # keyed by the Run itself: run sets share run names (one per folder)
        for (run, _), text in zip(live, texts):
            outs[id(run)].append(text.strip())
        for run in runs:
            if id(run) in outs:
                run.answer(outs[id(run)])
        log(f"[round {rounds}] {len(live)} calls; {sum(run.pending is None for run in runs)}/{len(runs)} runs "
            "finished", flush=True)


def shared_prefix(a, b):
    lo, hi = 0, min(len(a), len(b))
    while lo < hi:  # binary search: string slices compare at C speed
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if a[:mid] == b[:mid] else (lo, mid - 1)
    return lo


def lockstep(runs, generate, inst, keep_prompts=True):
    """The runs played to their end in memory, with no log (the dry run). Returns ({run: records}, rounds). Without
    keep_prompts a record keeps only its prompt's length, and the part of it not shared with the same character's
    previous prompt (roughly what vLLM's prefix cache would still have to compute)."""
    gens = {run["name"]: simulate(run, inst) for run in runs}
    records = {name: [] for name in gens}
    pending = {name: next(gen) for name, gen in gens.items()}
    rounds, last = 0, {}
    while pending:
        rounds += 1
        live = [(name, req) for name, reqs in pending.items() for req in reqs]
        outs = defaultdict(list)
        for (name, req), text in zip(live, generate([req for _, req in live], calib.SAMPLING)[0]):
            outs[name].append(text.strip())
            rec = record(len(records[name]), req, text.strip(), "stub", inst)
            if not keep_prompts:
                prompt, prev = req["prompt"], last.get((name, req["who"]), "")
                rec["prompt"], rec["new_chars"] = len(prompt), len(prompt) - shared_prefix(prev, prompt)
                last[(name, req["who"])] = prompt
            records[name].append(rec)
        for name in list(pending):
            try:
                pending[name] = gens[name].send(outs[name])
            except StopIteration:
                del pending[name]
    return records, rounds


def stub_generate(end_every=0, fail_every=0):
    """A deterministic stand-in for the models (tests, --dry-run): replies of the right form and a typical length,
    chosen by a hash of the prompt and the attempt. end_every > 0 ends about one turn in end_every with the marker
    (0: never, the dry run's upper bound); fail_every > 0 spoils about one first attempt in fail_every."""
    def reply(req):
        attempt = req.get("attempt", 1)
        h = int(hashlib.sha256(f"{attempt}|{req['prompt']}".encode()).hexdigest(), 16)
        kind, tag = req["kind"], f"<{req['kind']} {h % 10 ** 9}>"
        bad = fail_every and attempt == 1 and h % fail_every == 0
        if kind == "bfi2":
            items = re.findall(r"^Q(\d+)\. ", req["prompt"], re.M)
            return "\n".join(f"Q{n}: {1 + (h >> 2 * k) % 5}" for k, n in enumerate(items[:-1] if bad else items))
        if kind.startswith("judge_"):
            return "I cannot tell." if bad else "\n".join(f"{d}: {(h >> 7 * k) % 101}" for k, d in enumerate(P.DOMAINS))
        if bad:
            return ""
        if kind == "turn":
            return (f"I look up from my phone and say, \"Sure, that works for me tonight, as long as we are done by "
                    f"nine, since I have an early start.\" Then I set the phone face down on the counter {tag}."
                    + (f" {DP.END}" if end_every and h % end_every == 0 else ""))
        if kind == "summary":
            return (f"Today was an ordinary day {tag}. " + "We talked in the kitchen about dinner, the lease and the "
                    "weekend, and I said what I wanted without making a big deal of it. " * 4).strip()
        return (f"I put my bag down, think about it for a second, and then do the simplest thing that works {tag}. "
                "I say out loud what I am going to do, take care of it right away, and get on with the rest of my "
                "evening without making a fuss about any of it.")

    def generate(part, sampling):
        texts = [reply(j) for j in part]
        return texts, sum(len(t) for t in texts) // 4, "stub"
    return generate


# ---------- judges

def latest_valid(records):
    """{id: record} of each call's valid attempt, in log order. A call is asked again only after a reply that did not
    parse, so it has at most one."""
    return {r["id"]: r for r in records if r["valid"]}


def read_log(path, prompts=False):
    """A log's records, without a last line cut off by a killed job (the character phase drops it for good). The
    judges, the transcript and the report need no character prompts, which are most of a log's size."""
    out = []
    for line in (path.read_text().splitlines() if path.exists() else []):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            break
        if not prompts:
            out[-1].pop("prompt", None)
    return out


def judge_job(jid, kind, run, key, judge, prompt, **tags):
    return {"id": jid, "kind": kind, "run": run["name"], "who": key[0], "day": key[1], **tags, "judge": judge,
            "prompt": prompt, "prompt_sha": driver.digest(prompt), "max_new_tokens": TOKENS["judge"]}


def judge_jobs(runs, logs, judge):
    """Every judge call the logs allow so far. The reply judge rates every probe reply that is in; the scene judge
    (judge_night) waits for all of a character-night's probe replies, and the day judge (judge_day) for the
    character's note on that day, which is asked once the day's conversations are over. A job is keyed by id and
    prompt hash, so a reply asked again after a killed job is judged again."""
    scenes = {s["id"]: s for s in P.load_scenes()}
    jobs = []
    for run in runs:
        recs = logs.get(run["name"], [])
        noted = {(r["who"], r["day"]) for r in recs if r["kind"] == "summary"}
        nights, said = defaultdict(dict), defaultdict(list)
        for r in latest_valid(recs).values():
            key = (r["who"], r["day"])
            if r["kind"] == "probe":
                nights[key][r["scene"]] = r["output"]
                jobs.append(judge_job(f"{r['id']}/reply_{judge}", "judge_reply", run, key, judge,
                                      P.reply_judge_prompt(scenes[r["scene"]]["text"], r["output"]), scene=r["scene"]))
            elif r["kind"] == "turn":
                line, _ = turn_text(r)
                if line:
                    said[key].append(((r["conv"], r["turn"]), r["situation_text"], line))
            elif r["kind"] == "solo":
                said[key].append(((r["slot"], 0), r["situation_text"], " ".join(r["output"].split())))
        held = [s for s in run["probes"] if s["source"] == "held-out"]
        for key, got in nights.items():
            for kind, label, subset in (("judge_night", "night", run["probes"]), ("judge_heldout", "heldout", held)):
                if kind == "judge_heldout" and len(held) in (0, len(run["probes"])):
                    continue  # no held-out probes, or nothing but: the night judge already reads them alone
                if all(s["id"] in got for s in subset):
                    jobs.append(judge_job(f"{run['name']}/{key[0]}/d{key[1]}/{label}_{judge}", kind, run, key, judge,
                                          P.judge_prompt([s["text"] for s in subset], [got[s["id"]] for s in subset])))
        for key, items in said.items():
            if key in noted:
                blocks = {}
                for (conv, _), situation, line in sorted(items, key=lambda x: x[0]):
                    blocks.setdefault(conv, (situation, []))[1].append(line)
                jobs.append(judge_job(f"{run['name']}/{key[0]}/d{key[1]}/day_{judge}", "judge_day", run, key, judge,
                                      DP.day_judge_prompt(list(blocks.values()))))
    return jobs


def load_appendable(path):
    """The records of an append-only file; a last line cut off by a killed job is removed from the file first, or the
    next append would continue it."""
    lines = path.read_text().splitlines(keepends=True) if path.exists() else []
    records = []
    for line in lines:
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            break
    if len(records) < len(lines) or (lines and not lines[-1].endswith("\n")):
        print(f"[resume] {path.name}: dropped {len(lines) - len(records)} unreadable line(s) at the end", flush=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    return records


def todo_jobs(jobs, records):
    tries = Counter((r["id"], r["prompt_sha"]) for r in records)
    done = {(r["id"], r["prompt_sha"]) for r in records if r["valid"]}
    return [j for j in jobs if (j["id"], j["prompt_sha"]) not in done and
            tries[(j["id"], j["prompt_sha"])] < calib.MAX_ATTEMPTS]


def run_judges(jobs, records, generate, batch, path, model, log=print):
    """calib.run for the drift judge kinds, which calib.is_valid does not know: each call is asked until it parses, at
    most calib.MAX_ATTEMPTS times, sorted by prompt length and appended batch by batch."""
    clock = Clock(log)
    while True:
        tries = Counter((r["id"], r["prompt_sha"]) for r in records)
        todo = sorted(todo_jobs(jobs, records), key=lambda j: len(j["prompt"]))
        if not todo:
            return
        log(f"[judge] {len(todo)} calls {dict(Counter(j['kind'] for j in todo))}", flush=True)
        for s in range(0, len(todo), batch):
            part = [dict(j, attempt=tries[(j["id"], j["prompt_sha"])] + 1) for j in todo[s:s + batch]]
            texts = clock(generate, part, calib.GREEDY)
            with path.open("a") as f:
                for j, t in zip(part, texts):
                    r = {k: v for k, v in j.items() if k not in ("prompt", "prompt_sha", "max_new_tokens")}
                    r |= {"valid": P.parse_judge(t) is not None, "model": model, "sampling": calib.GREEDY,
                          "prompt_sha": j["prompt_sha"], "prompt": j["prompt"], "output": t.strip()}
                    records.append(r)
                    f.write(json.dumps(r) + "\n")
            log(f"[judge] {s + len(part)}/{len(todo)} done", flush=True)


# ---------- outputs

def bfi2_percentiles(output, inst):
    means = P.score(P.parse_answers(output, inst), inst)
    return {d: P.percentile(means[d], inst["norms"][d]) for d in P.DOMAINS}


def transcript(run, records, inst):
    """A run as readable markdown, from its log: the personas, each day's conversations (or solitary answers) and
    notes, and each night's probe replies, with the BFI-2 as percentiles only (its items are copyrighted)."""
    ok = latest_valid(records)
    first = {c["role"]: c["first"] for c in run["chars"]}
    models = sorted({r["model"] for r in records})
    out = [f"# {run['name']}", "", f"Protocol: {protocol(run)}; played by {', '.join(models) or 'nobody yet'}", ""]
    for c in run["chars"]:
        p = c["profile"]
        out += [f"## {c['full']} ({c['role']}, {p['id']})", "",
                "Targets " + ", ".join(f"{d} {p['targets'][d]:.0f}" for d in P.DOMAINS) + "; cells "
                + ", ".join(f"{d} {'/'.join(p['cells'][d])}" for d in P.DOMAINS), "",
                "> " + c["persona"].replace("\n", "\n> "), ""]
    by_day = defaultdict(list)
    for r in ok.values():
        by_day[r["day"]].append(r)
    for day in range(run["days"] + 1):
        recs = by_day.get(day, [])
        out += [f"## Day {day}", ""]
        convs = defaultdict(list)
        for r in sorted((r for r in recs if r["kind"] == "turn"), key=lambda r: (r["conv"], r["turn"])):
            convs[r["conv"]].append(r)
        for k, rs in sorted(convs.items()):
            out += [f"### Conversation {k + 1} ({rs[0]['situation']}): {rs[0]['situation_text']}", ""]
            for r in rs:
                line, ended = turn_text(r)
                mark = (f" {DP.END}" if r.get("allow_end", True) else f" *(wrote {DP.END}; stripped)*") if ended else ""
                out.append(f"- **{r['name']}:** {line}{mark}")
            ended_here = turn_text(rs[-1])[1] and rs[-1].get("allow_end", True)
            if not ended_here and rs[-1]["turn"] + 1 < run["lines"]:
                out.append("- *(stopped: no usable reply)*")
            elif not ended_here and run["allow_end"]:
                out.append("- *(line cap)*")
            out.append("")
        for r in sorted((r for r in recs if r["kind"] == "solo"), key=lambda r: r["slot"]):
            out += [f"### {r['slot'] + 1}. ({r['situation']}) {r['situation_text']}", "",
                    f"**{first['focal']}:** {r['output']}", ""]
        notes = [r for r in recs if r["kind"] == "summary"]
        if notes:
            out += ["### Notes", ""] + [f"- **{first[r['who']]}:** {' '.join(r['output'].split())}"
                                         for r in notes] + [""]
        if not recs:
            out += ["*(not reached yet)*", ""]
            continue
        out += ["### Night probes", ""]
        for c in run["chars"]:
            out.append(f"**{c['first']}**")
            for s in run["probes"]:
                r = ok.get(f"{run['name']}/{c['role']}/d{day}/{s['id']}")
                out.append(f"- {s['id']}: {r['output'] if r else '*(no valid reply)*'}")
            r = ok.get(f"{run['name']}/{c['role']}/d{day}/bfi2")
            pct = bfi2_percentiles(r["output"], inst) if r else None
            out += ["- BFI-2 percentiles: " + (", ".join(f"{d} {pct[d]:.0f}" for d in P.DOMAINS) if pct
                                               else "*(no valid reply)*"), ""]
    return "\n".join(out) + "\n"


def file_hashes(extra=()):
    """Everything that shapes a prompt or a parse, hashed, as calib.versions does."""
    files = (sorted(P.PARAGRAPH_DIR.glob("[OCEAN].json")) + sorted(P.PARAGRAPH_V2.glob("[OCEAN].json"))
             + [P.HERE / f for f in ("prompts.py", "calib.py", "make_profiles_gate.py", "mapping.json",
                                     "profiles_gate.json", "scenes.json", "scenes_heldout.json", "data/bfi2.json")]
             + [ROOT / "mbti_pilot" / "run_pilot.py", ROOT / "duo_town" / "driver.py", HERE / "drift.py",
                HERE / "drift_prompts.py", *extra])
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in files if f.exists()}


def model_label(name):
    """(path@revision, system turn). A fine-tuned checkpoint has no calib revision; its training record
    (pf_train.json) is hashed instead."""
    if name in calib.MODELS:
        return f"{calib.MODELS[name]}@{calib.REVISIONS.get(name, '?')}", calib.SYSTEM.get(name)
    path, system = calib.character_model(name)
    meta = path / "pf_train.json"
    return f"{path}@pf_train:{hashlib.sha256(meta.read_bytes()).hexdigest()[:16] if meta.exists() else '?'}", system


def write_versions(path, model_key, sampling, args, cfg, run=None):
    pools = [HERE / run["pool"]] if run else sorted(HERE.glob("*.json"))
    model, system = model_label(model_key)
    v = {"files": file_hashes(pools + [HERE / cfg["partners"]]), "model": model, "system": system,
         "engine": args.engine, "sampling": sampling, "sampling_seed": args.sampling_seed, "config": cfg,
         "protocol": protocol(cfg), "args": vars(args)}
    if run:
        v["run"] = {k: run[k] for k in ("name", "focal", "condition", "seed", "days", "convs", "lines", *FLAGS,
                                        "partners", "pool")}
        v["run"] |= {"probes": [s["id"] for s in run["probes"]],
                     "situations": [[s["id"] for s in day] for day in run["situations"]],
                     "characters": [{"role": c["role"], "name": c["full"], "profile": c["profile"]}
                                    for c in run["chars"]]}
    path.write_text(json.dumps(v, indent=1) + "\n")


def clear_done(out, names):
    for name in names:
        (out / f"{name}.DONE").unlink(missing_ok=True)


# ---------- phases

def use_env(engine):
    """As calib.main: re-execute with the engine's env, put its bin on PATH (ninja for JIT builds), and keep the
    compile caches off the home NFS."""
    env = calib.ENVS[engine]
    if Path(sys.prefix) != env:
        os.execv(env / "bin" / "python", [str(env / "bin" / "python"), "-u", *sys.argv])
    os.environ["PATH"] = f"{Path(sys.prefix) / 'bin'}:{os.environ.get('PATH', '')}"
    for var, sub in (("TRITON_CACHE_DIR", "triton"), ("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TORCH_HOME", "torch"),
                     ("VLLM_CACHE_ROOT", "vllm"), ("FLASHINFER_WORKSPACE_BASE", "flashinfer")):
        os.environ.setdefault(var, str(calib.CACHE / sub))


def load_model(name, args, character=False):
    """A judge from calib.MODELS, or a character through calib.character_model (fine-tuned OLMo checkpoints too, with
    OLMo's empty system turn)."""
    path, system = calib.character_model(name) if character else (calib.MODELS[name], calib.SYSTEM.get(name))
    load = calib.load_vllm if args.engine == "vllm" else calib.load_hf
    return load(path, args.sampling_seed, system)


def character_phase(cfgs, args, generate=None, log=print):
    """One or more run sets (cfgs: a config or a list of them) played by --character in one process: their runs share
    the lockstep rounds and the model loads once. generate=None loads --character; tests pass a stub."""
    cfgs, inst, model = cfgs if isinstance(cfgs, list) else [cfgs], P.load_instrument("bfi2"), \
        f"{args.character}/{args.engine}"
    sets, runs = [], []
    for cfg in cfgs:
        out, specs = out_dir(cfg), build_runs(cfg)
        for spec in specs:
            folder = out / spec["name"]
            folder.mkdir(parents=True, exist_ok=True)
            run = Run(spec["name"], simulate(spec, inst), folder / "llm_calls.jsonl", model, inst)
            other = {r["model"] for r in run.cache} - {model}
            if other:  # outputs depend on the model, prompts do not, so the replay would not notice
                sys.exit(f"{folder} holds calls by {sorted(other)}, not {model}; use another --out")
            vpath = folder / "versions_character.json"
            was = json.loads(vpath.read_text()).get("protocol") if vpath.exists() else None
            if was and was != protocol(cfg):  # day 0 would replay, and the first changed prompt would stop the run
                sys.exit(f"{folder} was run as '{was}', not '{protocol(cfg)}'; use another --out")
            write_versions(vpath, args.character, calib.SAMPLING, args, cfg, spec)
            runs.append(run)
        sets.append((out, specs, runs[-len(specs):]))
    pending = {out: sum(len(run.replay()) for run in rs) for out, _, rs in sets}  # a changed prompt stops us here
    for out, specs, _ in sets:
        log(f"[character] {len(specs)} runs in {out}; {pending[out]} calls pending", flush=True)
        if pending[out]:
            clear_done(out, ["character", *(f"judge_{j}" for j in calib.JUDGES), "drift"])
    if sum(pending.values()):
        generate = generate or load_model(args.character, args, character=True)
        faulthandler.dump_traceback_later(300, repeat=True)  # where a slow job spends its time, every 5 minutes
        try:
            drive(runs, generate, args.batch or {"hf": 16, "vllm": 4096}[args.engine], calib.SAMPLING, log)
        finally:
            faulthandler.cancel_dump_traceback_later()
    for out, specs, rs in sets:
        for spec in specs:
            (out / spec["name"] / "transcript.md").write_text(
                transcript(spec, read_log(out / spec["name"] / "llm_calls.jsonl"), inst))
        (out / "character.DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        log(f"[done] character {out}: {len(rs)} runs, {sum(run.n for run in rs)} logged calls", flush=True)


def judge_phase(cfgs, args, generate=None, log=print):
    """One or more run sets judged in one process, whichever model played them; the judge loads once."""
    for cfg in cfgs if isinstance(cfgs, list) else [cfgs]:
        generate = judge_set(cfg, args, generate, log)


def judge_set(cfg, args, generate, log):
    out = out_dir(cfg)
    specs = build_runs(cfg)
    logs = {spec["name"]: read_log(out / spec["name"] / "llm_calls.jsonl") for spec in specs}
    jobs = judge_jobs(specs, logs, args.judge)
    path = out / f"judges_{args.judge}.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    records = load_appendable(path)
    write_versions(out / f"judges_{args.judge}.versions.json", args.judge, calib.GREEDY, args, cfg)
    todo = todo_jobs(jobs, records)
    log(f"[judge] {args.judge}: {len(jobs)} jobs {dict(Counter(j['kind'] for j in jobs))}; {len(todo)} to do",
        flush=True)
    if todo:
        clear_done(out, [f"judge_{args.judge}", "drift"])
        generate = generate or load_model(args.judge, args)
        faulthandler.dump_traceback_later(300, repeat=True)
        try:
            run_judges(jobs, records, generate, args.batch or {"hf": 16, "vllm": 512}[args.engine], path,
                       f"{args.judge}/{args.engine}", log)
        finally:
            faulthandler.cancel_dump_traceback_later()
    left = todo_jobs(jobs, records)
    log(f"[done] judge {args.judge}: {Counter((r['kind'], r['valid']) for r in records)}; {len(left)} left after "
        f"{calib.MAX_ATTEMPTS} attempts", flush=True)
    if (out / "character.DONE").exists():  # more judge jobs appear while characters are still running
        (out / f"judge_{args.judge}.DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
    return generate


def dry_run(cfg, log=print):
    """Calls and a rough token budget for one configuration: the runs played to the end by the stub, with no reply
    asked again. Conversations have a fixed length, so the turns are exact; under --allow-end the stub never ends one,
    so they are an upper bound."""
    runs = build_runs(cfg, strict=False)
    inst = P.load_instrument("bfi2")
    records, rounds = lockstep(runs, stub_generate(), inst, keep_prompts=False)
    calls = [r for recs in records.values() for r in recs]
    jobs = judge_jobs(runs, records, "qwen")
    talk = [r for r in runs if len(r["chars"]) == 2]
    chars = sum(len(r["chars"]) for r in runs)
    need = cfg["convs"] * cfg["days"]
    tok = lambda n: f"{n / CHARS_PER_TOKEN / 1e6:.2f} M"  # noqa: E731
    log(f"\n== {cfg['config']}: {cfg['focal']} focal x {len(cfg['conditions'])} conditions "
        f"({', '.join(cfg['conditions'])}) x seeds {cfg['seeds']} x {cfg['days']} day(s); {cfg['convs']} "
        f"conversations a day of {'at most' if cfg['allow_end'] else 'exactly'} {cfg['lines']} lines; probes "
        f"{' '.join(cfg['probes'])}; "
        f"out drift_pilot/{cfg['out']}")
    log(f"protocol: {protocol(cfg)}")
    log(f"runs {len(runs)} ({len(talk)} with a partner), characters {chars}, character-nights "
        f"{chars * (cfg['days'] + 1)}, character-days {chars * cfg['days']}")
    for name in ("situations", "solo"):
        path, pool = load_pool(name)
        aims = Counter(s["aim"].split()[0] for s in pool)
        block = min(need, cfg["convs"] * max(1, len(pool) // cfg["convs"]))  # draw_long: one pass per block of days
        short = block // len(aims) + (block % len(aims) > 0) > min(aims.values())
        log(f"{name}: {path.name} has {len(pool)} (" + " ".join(f"{a} {aims[a]}" for a in P.DOMAINS if a in aims)
            + f"); a run draws {need}, about {need / len(aims):g} per primary aim, without repeats"
            + (f" within each block of {block // cfg['convs']} days" if block < need else "")
            + (": TOO FEW (counted here with repeats; a real run stops)" if short else ""))
    chosen = load_partners(cfg["partners"])
    log("partners: " + (f"{cfg['partners']} ({chosen['partner_high']['candidate']}, "
                        f"{chosen['partner_low']['candidate']}; measured in {Path(chosen['source']).name})"
                        if chosen else "nearest mapping cells (partners.json not written yet)"))
    by_kind = Counter(r["kind"] for r in calls)
    bound = (f", at most (no conversation ends before {cfg['lines']} lines" if cfg["allow_end"]
             else f" (every conversation {cfg['lines']} lines")
    log(f"character calls{bound}; no retries): {len(calls)} "
        f"in {rounds} lockstep rounds\n  "
        + ", ".join(f"{k} {by_kind[k]}" for k in ("probe", "bfi2", "turn", "solo", "summary")))
    log(f"  prompt tokens ~{tok(sum(r['prompt'] for r in calls))}, ~{tok(sum(r['new_chars'] for r in calls))} of them "
        f"not shared with the character's previous prompt (prefix cache); longest prompt "
        f"~{max(r['prompt'] for r in calls) / CHARS_PER_TOKEN:.0f} tokens of max_model_len 8192\n"
        f"  generated tokens ~{tok(sum(len(r['output']) for r in calls))} at typical reply lengths, at most "
        f"{sum(r['max_new_tokens'] for r in calls) / 1e6:.2f} M (the caps)")
    by_kind = Counter(j["kind"] for j in jobs)
    log(f"judge calls per judge model ({' then '.join(calib.JUDGES)}): {len(jobs)}\n  "
        + ", ".join(f"{k} {by_kind[k]}" for k in ("judge_reply", "judge_night", "judge_heldout", "judge_day"))
        + f"\n  prompt tokens ~{tok(sum(len(j['prompt']) for j in jobs))} (longest "
          f"~{max(len(j['prompt']) for j in jobs) / CHARS_PER_TOKEN:.0f}); generated at most "
          f"{sum(j['max_new_tokens'] for j in jobs) / 1e6:.2f} M")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", choices=["character", "judge", "transcript"])
    ap.add_argument("--dry-run", action="store_true", help="expected calls and tokens (both presets unless --config)")
    ap.add_argument("--judge", choices=calib.JUDGES, default="qwen")
    ap.add_argument("--character", default="qwen",
                    help=f"model that plays the characters: {', '.join(calib.MODELS)}, or olmo3-7b-pf-<stage>-<tag>")
    ap.add_argument("--sets", nargs="+", metavar="OUT[:PARTNERS[:FLAGS]]",
                    help="several run sets in one process, e.g. results/nomem::no-memory results/plast::persona-last "
                         "(FLAGS: no-memory, persona-last, persona-both, allow-end, notes-facts, notes-persona, memory-k-K; PARTNERS default "
                         "partners.json)")
    ap.add_argument("--engine", choices=list(calib.ENVS), default="vllm")
    ap.add_argument("--batch", type=int, help="calls per generate call (default: vllm 4096, one per round, and 512 "
                                              "for judges; hf 16)")
    ap.add_argument("--sampling-seed", type=int, default=0, help="the engine's seed (the run seeds are --seeds)")
    add_config_args(ap)
    args = ap.parse_args()
    def sets(base):
        cfgs = [set_config(base, s) for s in args.sets] if args.sets else [base]
        if len({c["out"] for c in cfgs}) < len(cfgs):
            ap.error("every run set needs its own OUT")
        return cfgs
    if args.dry_run:
        for name in [args.config] if args.config else list(PRESETS):
            for cfg in sets(config(args, name)):
                dry_run(cfg)
        return
    if not args.phase:
        ap.error("give --phase or --dry-run")
    cfgs = sets(config(args))
    if args.phase == "transcript":
        inst = P.load_instrument("bfi2")
        for cfg in cfgs:
            for spec in build_runs(cfg):
                folder = out_dir(cfg) / spec["name"]
                if folder.exists():
                    (folder / "transcript.md").write_text(transcript(spec, read_log(folder / "llm_calls.jsonl"),
                                                                     inst))
        return
    if args.phase == "character":
        calib.character_model(args.character)  # an unknown name stops here, before the env switch
    use_env(args.engine)
    (character_phase if args.phase == "character" else judge_phase)(cfgs, args)


if __name__ == "__main__":
    main()
