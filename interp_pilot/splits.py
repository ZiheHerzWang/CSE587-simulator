"""Profiles, scene assignments and job lists for the interpretability pilot (DESIGN.md, Data). Jobs have calib.py's
shape, so calib.run plays them with the same prompts, retries and record format as the teammate's A and B runs."""
import random
import sys

import config

sys.path.append(str(config.BIGFIVE))
import prompts as P  # noqa: E402


def probe_train_profiles():
    """T0201-T0800: clear of B's first best-of-n run (T0001-T0200); text versions A and C only."""
    return P.load_json("train/profiles_train.json")[200:800]


def probe_val_profiles():
    return P.load_json("profiles_pull.json")


def default_profiles():
    return [{"id": f"D-{shell}", "shell": shell, "order": list(P.DOMAINS), "cells": {d: None for d in P.DOMAINS},
             "preamble": False} for shell in P.SHELLS]


def train_scenes_for(pid, scenes):
    """One scene aimed at each domain, then three more, all distinct; seeded by the profile id."""
    rng = random.Random(f"interp/{pid}")
    picked = []
    for d in P.DOMAINS:
        picked.append(rng.choice([s for s in scenes if d in s["aim"].split() and s not in picked]))
    picked += rng.sample([s for s in scenes if s not in picked], config.N_TRAIN_SCENES - len(picked))
    return sorted(picked, key=lambda s: s["id"])


def scene_jobs(split, profiles, scenes_for, n, paragraphs):
    jobs = []
    for p in profiles:
        text = P.persona(p, paragraphs)
        for s in scenes_for(p["id"]):
            for j in range(n):
                jobs.append({"id": f"{split}/{p['id']}/{s['id']}/k{j}", "kind": "scene", "profile": p["id"],
                             "split": split, "scene": s["id"], "sample": j,
                             "prompt": P.scene_prompt(text, s["text"]), "max_new_tokens": 200})
    return jobs


def story_jobs(split, profiles, paragraphs):
    jobs = []
    for p in profiles:
        text = P.traits(p, paragraphs)
        if text:
            jobs.append({"id": f"story/{p['id']}", "kind": "story", "profile": p["id"], "split": split,
                         "prompt": P.story_judge_prompt(text), "max_new_tokens": 40})
    return jobs


def ipip_jobs(split, profiles, paragraphs, inst):
    """In-character IPIP-50 (user-approved 2026-11-28): calib's job id, item order and prompt, one administration."""
    jobs = []
    for p in profiles:
        jid = f"{p['id']}/ipip50_0"
        order = P.item_order(jid, inst)
        jobs.append({"id": jid, "kind": "ipip50", "profile": p["id"], "split": split, "order": order,
                     "prompt": P.questionnaire_prompt(P.persona(p, paragraphs), inst, order),
                     "max_new_tokens": 8 * len(order)})
    return jobs


def all_ipip_jobs(paragraphs, inst):
    return [j for split, profiles in (("probe_train", probe_train_profiles()), ("probe_val", probe_val_profiles()),
                                      ("default", default_profiles()))
            for j in ipip_jobs(split, profiles, paragraphs, inst)]


def gen_jobs(paragraphs):
    """(story jobs, scene jobs) for probe-train, probe-val and default; the test split has none here."""
    train_scenes, std = P.load_json("scenes_train.json"), P.load_json("scenes.json")
    plan = [("probe_train", probe_train_profiles(), lambda pid: train_scenes_for(pid, train_scenes)),
            ("probe_val", probe_val_profiles(), lambda pid: std),
            ("default", default_profiles(), lambda pid: train_scenes + std)]
    stories = [j for split, profiles, _ in plan for j in story_jobs(split, profiles, paragraphs)]
    scenes = [j for split, profiles, scenes_for in plan
              for j in scene_jobs(split, profiles, scenes_for, config.SAMPLES[split], paragraphs)]
    return stories, scenes


def scenes_by_id():
    return {s["id"]: s for s in P.load_json("scenes_train.json") + P.load_json("scenes.json")}


def reply_jobs(scene_records, scenes):
    """One Qwen reply-judge job per scene id, from its first valid record."""
    seen, jobs = set(), []
    for r in scene_records:
        if r["kind"] != "scene" or not r["valid"] or r["id"] in seen:
            continue
        seen.add(r["id"])
        jobs.append({"id": f"{r['id']}/reply_qwen", "kind": "judge_reply", "profile": r["profile"],
                     "split": r["split"], "scene": r["scene"], "sample": r["sample"], "judge": "qwen",
                     "prompt": P.reply_judge_prompt(scenes[r["scene"]]["text"], r["output"]), "max_new_tokens": 40})
    return jobs
