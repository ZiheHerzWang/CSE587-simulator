import re

from oejts import DIMS, ITEMS, KEY, letter, parse_answers, parse_judge, raw_scores, to_unit
from run_pilot import N_ADMIN, SCENES, character_jobs, judge_jobs, load_profiles, story_judge_jobs

LABELS = re.compile(r"\b(introvert\w*|extrovert\w*|extravert\w*|intuiti\w*|sensing|perceiv\w*|judging|"
                    r"mbti|myers|briggs|jung\w*)\b|\b[EI][NS][TF][JP]\b", re.I)


def test_every_scale_spans_8_to_40_with_cutoff_at_midpoint():
    for scale, (_, weights) in KEY.items():
        high = {i: 3 for i in ITEMS} | {i: 5 if s > 0 else 1 for i, s in weights.items()}
        low = {i: 3 for i in ITEMS} | {i: 1 if s > 0 else 5 for i, s in weights.items()}
        assert raw_scores(high)[scale] == 40 and raw_scores(low)[scale] == 8
    assert to_unit(raw_scores({i: 3 for i in ITEMS})) == {d: 0.5 for d in DIMS}


def test_each_item_belongs_to_exactly_one_scale():
    used = [i for _, w in KEY.values() for i in w]
    assert sorted(used) == list(ITEMS)


def test_j_unit_value_is_reversed_from_raw_jp():
    planner = {i: 3 for i in ITEMS} | {1: 1, 5: 1, 9: 5, 13: 1, 17: 5, 21: 1, 25: 5, 29: 1}  # lists, tidy, organized...
    assert to_unit(raw_scores(planner))["J"] == 1.0


def test_letter_is_undecided_at_half():
    assert letter("E", 0.51) == "E" and letter("J", 0.49) == "P" and letter("T", 0.5) is None


def test_parse_answers_needs_all_32_once():
    full = "\n".join(f"Q{i}: {1 + i % 5}" for i in ITEMS)
    assert parse_answers(full) == {i: 1 + i % 5 for i in ITEMS}
    assert parse_answers("Sure!\n" + full.replace("Q7: 3", "Q7: 3 (a mix)")) is not None
    assert parse_answers(full.replace("Q7: 3\n", "")) is None
    assert parse_answers(full + "\nQ7: 2") is None


def test_parse_judge():
    assert parse_judge("E: 0.7\nN: 0.25\nT: 1\nJ: 0.0") == {"E": 0.7, "N": 0.25, "T": 1.0, "J": 0.0}
    assert parse_judge("E: 0.7\nN: 0.25\nT: 1") is None
    assert parse_judge("E: 1.5\nN: 0.25\nT: 1\nJ: 0") is None


def test_targets_balanced_and_persona_prompts_have_no_type_labels():
    profiles = load_profiles()
    targets = [p for p in profiles if p["target"]]
    assert len(targets) == 32
    for d in DIMS:
        assert sum(p["target"][d] > 0.5 for p in targets) == 16
    jobs = character_jobs(profiles)
    assert len(jobs) == len(profiles) * (N_ADMIN + len(SCENES))
    for j in jobs:
        persona = j["prompt"].split("\n\nAnswer this")[0].split("\n\nSituation:")[0]
        assert not LABELS.search(persona), j["id"]


def test_item_order_shuffled_per_administration_and_complete():
    jobs = [j for j in character_jobs(load_profiles()) if j["profile"] == "P01" and j["kind"] == "oejts"]
    orders = [[int(q) for q in re.findall(r"^Q(\d+)\. left", j["prompt"], re.M)] for j in jobs]
    assert all(sorted(o) == list(ITEMS) for o in orders)
    assert len({tuple(o) for o in orders}) == N_ADMIN


def test_judge_sees_scene_replies_but_not_the_persona():
    profiles = load_profiles()[:1]
    records = [{"id": f"P01/scene{k}", "kind": "scene", "valid": True, "output": f"reply {k}"} for k in range(len(SCENES))]
    (job,) = judge_jobs(profiles, records)
    assert "reply 5" in job["prompt"] and profiles[0]["story"] not in job["prompt"] and "Ethan" not in job["prompt"]
    assert judge_jobs(profiles, records[:-1]) == []


def test_story_judge_sees_only_the_story_for_the_32_targets():
    jobs = story_judge_jobs(load_profiles())
    assert len(jobs) == 32
    p01 = next(p for p in load_profiles() if p["id"] == "P01")
    assert p01["story"] in jobs[0]["prompt"] and "Ethan" not in jobs[0]["prompt"] and "Kent State" not in jobs[0]["prompt"]
