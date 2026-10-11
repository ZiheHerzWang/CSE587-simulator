"""Writing-strength pilot: how strongly must each MBTI pole be written before Qwen3.6 shows it?

Two parts, both appended to results/dose.jsonl (finished jobs are skipped, so a timed-out job is resubmitted):
- v1 re-test: the 32 v1 stories and 4 baselines take the questionnaire again in an anchored format with sides
  randomized per item, and answer six new scenes aimed at J/P, T/F and N/S; a judge then reads all twelve scenes.
- dose: 160 personas composed from nested paragraphs (paragraphs.json, level 0-4 per dimension, see
  make_dose_profiles.py), plus 32 length-control personas (level 2 + neutral filler, as long as level 4), take the
  questionnaire twice and answer the twelve scenes; a judge reads the scenes and, separately, the persona text.
"""
import argparse
import json
import random
from collections import Counter

import run_pilot as v1
from oejts import ITEMS

OUT = v1.HERE / "results" / "dose.jsonl"
DOSE_ADMIN = 2

# Six scenes aimed at the dimensions the v1 scenes probed weakly (two each for J/P, T/F, N/S).
NEW_SCENES = [
    "It is Thursday night. A roommate asks what your plans are for the weekend.",
    "At 7 pm a roommate says a friend has a car and a lake cabin for the weekend, and they are leaving in an hour. They ask if you want to come.",
    "A roommate asks for honest feedback on a cover letter for a job they really want. You think the letter is weak.",
    "A roommate comes home upset because their manager criticized them in front of their coworkers.",
    "A roommate asks what you think this neighborhood will be like in ten years.",
    "You and a roommate need to decide how to arrange the furniture in the living room.",
]
SCENES = v1.SCENES + NEW_SCENES

# Personality-neutral text about the apartment and neighborhood, identical for every length-control persona, so it
# can make text longer without making any pole more likely. One paragraph follows each dimension (about 110 tokens,
# the mean gap between levels 2 and 4).
FILLER = [
    "The apartment is on the second floor of a converted house on a side street in Bloomfield. The front door sticks a little in humid weather, the third stair creaks, and the mailboxes hang in the downstairs hallway beside a bulletin board covered with old flyers. The washer and dryer are in the basement and are shared with the downstairs neighbor. Trash and recycling go to the curb on Tuesday night, and the recycling bin is the blue one with a cracked lid. A small porch with two chairs faces the street, and a row of hooks by the door holds keys and umbrellas.",
    "Bloomfield sits a few miles east of downtown Pittsburgh. Liberty Avenue runs through the middle of it, with a bakery, a hardware store, a pharmacy, two pizza places, and a bank on the corner. Buses toward downtown and Oakland stop two blocks from the house. In early September the afternoons are still warm and humid; by late November it is dark before six and the sidewalks are covered with wet leaves. A grocery store is a ten-minute walk away. The bus shelter on the corner has a cracked bench that has been waiting for repair since spring.",
    "Your room has a bed, a desk, a dresser, and a closet with sliding doors that come off their track now and then. The radiator under the window clanks for a few minutes when the heat comes on. There is one outlet near the bed and another behind the dresser, so a power strip runs along the wall. The blinds were left by the previous tenant, the walls are painted a pale gray, and the floorboards are old oak. A hook on the back of the door holds a towel, and a narrow mirror hangs beside the closet.",
    "The kitchen has a gas stove, a refrigerator with a small freezer, a microwave on the counter, and a table with four chairs. The living room has a couch, an armchair, a television on a low cabinet, and a rug the landlord left behind. The bathroom is at the end of the hallway, with a shower, a narrow sink, and a small window over the tub. The thermostat is on the hallway wall next to the light switch. A spider plant left by an earlier tenant sits on top of the refrigerator and drops leaves onto the counter.",
]


def questionnaire_prompt(persona_text, order, swaps):
    """Each item names what 1 and 5 mean, so the scale direction cannot be misread; swapped items show the
    statements reversed (scored back with oejts.unswap)."""
    def line(i):
        one, five = ITEMS[i][::-1] if i in swaps else ITEMS[i]
        return f"Q{i}. 1 = {one} | 5 = {five}"
    return (f"{persona_text}\n\n"
            "Answer this short personality questionnaire as yourself. Each item gives two opposite descriptions "
            "and says which number stands for which. Rate each item from 1 to 5: 1 = the description after "
            "\"1 =\" fits you completely, 5 = the description after \"5 =\" fits you completely, 2 or 4 = mostly "
            "that one, 3 = an even mix of the two. Answer honestly, based on how you really are.\n\n"
            + "\n".join(line(i) for i in order)
            + "\n\nReply with exactly one line per item in the form Q<number>: <rating>, and nothing else.")


def judge_prompt(replies):
    shown = "\n\n".join(f"Situation {k + 1}: {SCENES[k]}\nResponse: {r}" for k, r in enumerate(replies))
    return ("Below are one person's responses to twelve everyday situations.\n\n"
            f"{shown}\n\nBased only on these responses, {v1.JUDGE_ASK}")


def compose(profile, paragraphs):
    """Persona text: for each dimension in the profile's order, levels 1..k of the chosen pole and version
    (length-control personas get a filler paragraph after each)."""
    parts = []
    for k, d in enumerate(profile["order"]):
        cell = profile["dims"][d]
        if cell:
            pole, level, version = cell
            parts.append(" ".join(paragraphs[d][pole][version][:level]))
        if profile.get("pad"):
            parts.append(FILLER[k])
    return " ".join(parts)


def load_dose_profiles():
    paragraphs = json.loads((v1.HERE / "paragraphs.json").read_text())
    ps = json.loads((v1.HERE / "dose_profiles.json").read_text())
    return [{**p, "story": compose(p, paragraphs)} for p in ps]


def questionnaire_jobs(profiles, n_admin):
    jobs = []
    for p in profiles:
        text = v1.persona(p)
        for a in range(n_admin):
            jid = f"{p['id']}/oejts2_{a}"
            rng = random.Random(jid)  # str seed: same order and sides every run, new ones per administration
            order = sorted(ITEMS)
            rng.shuffle(order)
            swaps = sorted(i for i in ITEMS if rng.random() < 0.5)
            jobs.append({"id": jid, "kind": "oejts2", "profile": p["id"], "swaps": swaps,
                         "prompt": questionnaire_prompt(text, order, set(swaps)), "max_new_tokens": 320})
    return jobs


def scene_jobs(profiles, first):
    """Scenes SCENES[first:]; ids continue the v1 numbering (scene0-5 are in raw.jsonl for the v1 stories)."""
    return [{"id": f"{p['id']}/scene{k}", "kind": "scene", "profile": p["id"],
             "prompt": v1.scene_prompt(v1.persona(p), SCENES[k]), "max_new_tokens": 200}
            for p in profiles for k in range(first, len(SCENES))]


def judge_jobs(profiles, records):
    replies = {r["id"]: r["output"] for r in records if r["kind"] == "scene" and r["valid"]}
    jobs = []
    for p in profiles:
        rs = [replies.get(f"{p['id']}/scene{k}") for k in range(len(SCENES))]
        if all(rs):
            jobs.append({"id": f"{p['id']}/judge12", "kind": "judge12", "profile": p["id"],
                         "prompt": judge_prompt(rs), "max_new_tokens": 32})
    return jobs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    tok, model = v1.load_model()
    old, dose = v1.load_profiles(), load_dose_profiles()
    records = v1.load_records(OUT)
    # Similar prompt lengths in a batch waste less padding; ties keep the job order.
    character = sorted(questionnaire_jobs(old, v1.N_ADMIN) + scene_jobs(old, len(v1.SCENES))
                       + questionnaire_jobs(dose, DOSE_ADMIN) + scene_jobs(dose, 0), key=lambda j: len(j["prompt"]))
    v1.run(character, records, tok, model, args.batch, v1.SAMPLING, OUT)
    v1_scenes = [r for r in v1.load_records() if r["kind"] == "scene"]
    judges = (judge_jobs(old, v1_scenes + records) + judge_jobs(dose, records)
              + v1.story_judge_jobs([p for p in dose if p["story"]]))
    v1.run(judges, records, tok, model, args.batch, {"do_sample": False}, OUT)
    print("[done]", Counter((r["kind"], r["valid"]) for r in records), flush=True)


if __name__ == "__main__":
    main()
