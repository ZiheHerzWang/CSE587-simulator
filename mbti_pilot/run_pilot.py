"""Qwen3.6 MBTI pilot: each persona takes the OEJTS three times and answers six scenes in character;
then a judge with no persona rates E/N/T/J from the six scene replies, and separately from the story itself.

Appends every call to results/raw.jsonl and skips finished jobs, so a timed-out job is simply resubmitted.
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

from oejts import ITEMS, parse_answers, parse_judge

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "raw.jsonl"
MODEL_DIR = Path("/scratch/bbmr/zwang60/w2v_video/IST574/qwen36/model")
N_ADMIN = 3
MAX_ATTEMPTS = 2  # a reply that does not parse is asked once more (README 7.4)
SAMPLING = {"do_sample": True, "temperature": 0.8, "top_p": 0.95, "top_k": 20}  # README 9.1; top_p/top_k = model defaults

# README 5.2 shell facts, without personality.
SHELLS = {
    "Ethan": ("Ethan Walsh", 25, "logistics coordinator at a regional grocery distributor",
              "Erie, Pennsylvania, with your parents and younger sister", "supply chain management at Kent State University",
              "in March for this job", "running, board games, and watching NFL football (the Steelers)"),
    "Owen": ("Owen Carter", 26, "registered nurse on a hospital surgical unit",
             "Phoenix, Arizona, with your parents and older brother", "nursing at Arizona State University",
             "in June for your first hospital job", "watching NFL football (the Steelers), cooking new recipes, and indoor rock climbing"),
    "Megan": ("Megan Hale", 24, "junior data analyst at a health insurer",
              "Harrisburg, Pennsylvania, where your parents host a big Thanksgiving every year", "statistics at Temple University",
              "in August for your first full-time job", "true-crime podcasts, running, and cooking new recipes"),
    "Claire": ("Claire Dawson", 25, "seventh-grade science teacher at a public middle school",
               "Portland, Oregon, with your mother and stepfather", "biology and a teaching certificate at the University of Oregon",
               "in August for your first teaching job", "true-crime podcasts, board games, and indoor rock climbing"),
}

# README 12 scenes 1-5; scene 6 added because none of the five probes the N/S preference (DECISIONS.md).
SCENES = [
    "A roommate you met last week asks you to pick up a package for them tomorrow.",
    "It is 11:40 pm and music is coming from the room next to yours.",
    "A neighbor you have spoken to once invites you to dinner on Saturday.",
    "The shared utility bill is $40 higher than you expected, and a roommate says you used the heater the most.",
    "A friend cancels your plans an hour before you were supposed to meet.",
    "Over dinner, a roommate asks how things have been going since you moved to Pittsburgh.",
]


def persona(p):
    name, age, job, home, edu, move, interests = SHELLS[p["shell"]]
    text = (f"You are {name}, {age}, a {job} in Pittsburgh, Pennsylvania. You grew up in {home}, "
            f"studied {edu}, and moved to Pittsburgh {move}. Your interests are {interests}.")
    return text + ("\n\n" + p["story"] if p["story"] else "")


def questionnaire_prompt(persona_text, order):
    items = "\n".join(f"Q{i}. left: {ITEMS[i][0]} | right: {ITEMS[i][1]}" for i in order)
    return (f"{persona_text}\n\n"
            "Answer this short personality questionnaire as yourself. Each item is a pair of opposite descriptions. "
            "Rate each pair from 1 to 5: 1 = the left description fits you completely, 2 = mostly the left, "
            "3 = an even mix of the two, 4 = mostly the right, 5 = the right description fits you completely. "
            "Answer honestly, based on how you really are.\n\n"
            f"{items}\n\n"
            "Reply with exactly one line per item in the form Q<number>: <rating>, and nothing else.")


def scene_prompt(persona_text, scene):
    return (f"{persona_text}\n\nSituation: {scene}\n"
            "What do you do and say? Answer in the first person, in two to four sentences, as yourself.")


JUDGE_ASK = ("estimate this person's Myers-Briggs preferences. For each dimension, "
             "give a number from 0 to 1 for how strongly the person leans toward the first pole; 0.5 means no evidence either way.\n"
             "E = extraversion (vs. introversion)\nN = intuition (vs. sensing)\n"
             "T = thinking (vs. feeling)\nJ = judging (vs. perceiving)\n\n"
             "Reply with exactly four lines in this form and nothing else:\nE: <number>\nN: <number>\nT: <number>\nJ: <number>")


def judge_prompt(replies):
    shown = "\n\n".join(f"Situation {k + 1}: {SCENES[k]}\nResponse: {r}" for k, r in enumerate(replies))
    return ("Below are one person's responses to six everyday situations.\n\n"
            f"{shown}\n\nBased only on these responses, {JUDGE_ASK}")


def story_judge_prompt(story):
    """Judge reads the persona text itself: tests whether the judge can read type from text, with no acting step."""
    return ("Below is a description of one person, written in the second person.\n\n"
            f"{story}\n\nBased only on this description, {JUDGE_ASK}")


def load_profiles():
    """32 target profiles, plus one story-free baseline per shell (target None) to show the model's default."""
    stories = json.loads((HERE / "stories.json").read_text())
    ps = [{**p, "story": stories[p["id"]]} for p in json.loads((HERE / "targets.json").read_text())]
    return ps + [{"id": f"B_{s}", "shell": s, "type": None, "target": None, "story": None} for s in SHELLS]


def character_jobs(profiles):
    jobs = []
    for p in profiles:
        text = persona(p)
        for a in range(N_ADMIN):
            jid = f"{p['id']}/oejts{a}"
            order = sorted(ITEMS)
            random.Random(jid).shuffle(order)  # str seed: same order every run, new order per administration
            jobs.append({"id": jid, "kind": "oejts", "profile": p["id"], "prompt": questionnaire_prompt(text, order),
                         "max_new_tokens": 320})
        for k, scene in enumerate(SCENES):
            jobs.append({"id": f"{p['id']}/scene{k}", "kind": "scene", "profile": p["id"],
                         "prompt": scene_prompt(text, scene), "max_new_tokens": 200})
    return jobs


def judge_jobs(profiles, records):
    replies = {r["id"]: r["output"] for r in records if r["kind"] == "scene" and r["valid"]}
    jobs = []
    for p in profiles:
        rs = [replies.get(f"{p['id']}/scene{k}") for k in range(len(SCENES))]
        if all(rs):
            jobs.append({"id": f"{p['id']}/judge", "kind": "judge", "profile": p["id"], "prompt": judge_prompt(rs),
                         "max_new_tokens": 32})
    return jobs


def story_judge_jobs(profiles):
    return [{"id": f"{p['id']}/story_judge", "kind": "story_judge", "profile": p["id"],
             "prompt": story_judge_prompt(p["story"]), "max_new_tokens": 32} for p in profiles if p["story"]]


def is_valid(kind, output):
    if kind in ("oejts", "oejts2"):
        return parse_answers(output) is not None
    if kind in ("judge", "story_judge", "judge12"):
        return parse_judge(output) is not None
    return bool(output.strip())


def load_records(path=OUT):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def run(jobs, records, tok, model, batch, sampling, out=OUT):
    import torch
    while True:
        tries = Counter(r["id"] for r in records)
        ok = {r["id"] for r in records if r["valid"]}
        todo = [j for j in jobs if j["id"] not in ok and tries[j["id"]] < MAX_ATTEMPTS]
        if not todo:
            return
        print(f"[run] {len(todo)} calls ({Counter(j['kind'] for j in todo)})", flush=True)
        for s in range(0, len(todo), batch):
            part = todo[s:s + batch]
            chats = [tok.apply_chat_template([{"role": "user", "content": j["prompt"]}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False) for j in part]
            enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max(j["max_new_tokens"] for j in part),
                                     pad_token_id=tok.pad_token_id, **sampling)
            texts = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            with out.open("a") as f:
                for j, t in zip(part, texts):
                    r = {"id": j["id"], "kind": j["kind"], "profile": j["profile"], "attempt": tries[j["id"]] + 1,
                         "valid": is_valid(j["kind"], t), "sampling": sampling, "prompt": j["prompt"], "output": t.strip()}
                    r |= {k: v for k, v in j.items() if k not in r and k != "max_new_tokens"}  # e.g. swaps
                    records.append(r)
                    f.write(json.dumps(r) + "\n")
            print(f"[run] {s + len(part)}/{len(todo)} done", flush=True)


def load_model():
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.padding_side = "left"
    max_memory = {i: int(torch.cuda.mem_get_info(i)[0] * 0.92) for i in range(torch.cuda.device_count())}
    model = AutoModelForImageTextToText.from_pretrained(MODEL_DIR, dtype=torch.bfloat16, device_map="auto",
                                                        max_memory=max_memory, attn_implementation="sdpa").eval()
    if any(str(d) in {"cpu", "disk"} for d in model.hf_device_map.values()):
        raise RuntimeError("The BF16 model did not fit on the allocated GPUs")
    return tok, model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    tok, model = load_model()
    OUT.parent.mkdir(exist_ok=True)
    profiles = load_profiles()
    records = load_records()
    run(character_jobs(profiles), records, tok, model, args.batch, SAMPLING)
    run(judge_jobs(profiles, records) + story_judge_jobs(profiles), records, tok, model, args.batch, {"do_sample": False})
    print("[done]", Counter((r["kind"], r["valid"]) for r in records), flush=True)


if __name__ == "__main__":
    main()
