import json
import re

import run_pilot as v1
from oejts import ITEMS, parse_answers, unswap
from run_dose import FILLER, SCENES, compose, judge_jobs, load_dose_profiles, questionnaire_jobs, scene_jobs
from test_pilot import LABELS

PARAGRAPHS = json.loads((v1.HERE / "paragraphs.json").read_text())
STOP = set("a an the you your to of and or in on at for with by is are be it that this as from than when what "
           "who why will".split())


def test_unswap_reverses_only_swapped_items():
    assert unswap({1: 1, 2: 4, 3: 5}, {2, 3}) == {1: 1, 2: 2, 3: 1}


def test_anchored_prompt_names_both_ends_and_reverses_swapped_items():
    (job,) = questionnaire_jobs(v1.load_profiles()[:1], 1)
    lines = dict(re.findall(r"^Q(\d+)\. (1 = .*)$", job["prompt"], re.M))
    assert sorted(map(int, lines)) == list(ITEMS)
    for i in ITEMS:
        one, five = ITEMS[i][::-1] if i in job["swaps"] else ITEMS[i]
        assert lines[str(i)] == f"1 = {one} | 5 = {five}"


def test_sides_and_order_differ_by_administration_but_are_stable():
    a = questionnaire_jobs(v1.load_profiles()[:1], 3)
    assert len({tuple(j["swaps"]) for j in a}) == 3 and len({j["prompt"] for j in a}) == 3
    assert [j["prompt"] for j in a] == [j["prompt"] for j in questionnaire_jobs(v1.load_profiles()[:1], 3)]


def test_scoring_round_trip_recovers_true_answers():
    (job,) = questionnaire_jobs(v1.load_profiles()[:1], 1)
    true = {i: 1 + i % 5 for i in ITEMS}
    shown = "\n".join(f"Q{i}: {6 - a if i in job['swaps'] else a}" for i, a in true.items())
    assert unswap(parse_answers(shown), set(job["swaps"])) == true


def test_paragraphs_complete_and_nested_levels_grow():
    for d, poles in {"E": "EI", "N": "NS", "T": "TF", "J": "JP"}.items():
        for pole in poles:
            for version in "AB":
                parts = PARAGRAPHS[d][pole][version]
                assert len(parts) == 4 and all(p.strip() for p in parts), (d, pole, version)
                words = [len(" ".join(parts[:k]).split()) for k in (1, 2, 3, 4)]
                assert words == sorted(words) and 8 <= words[0] <= 25 and words[3] <= 175, (d, pole, version, words)


def test_paragraphs_have_no_labels_gender_or_questionnaire_echo():
    gendered = re.compile(r"\b(he|she|his|her|him|boyfriend|girlfriend)\b", re.I)
    content = lambda s: {w.rstrip("s") for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP}
    items = [content(s) for pair in ITEMS.values() for s in pair]
    texts = [(d, pole, version, parts) for d, poles in PARAGRAPHS.items()
             for pole, versions in poles.items() for version, parts in versions.items()]
    for d, pole, version, parts in texts + [("filler", "-", str(k), [f]) for k, f in enumerate(FILLER)]:
        for sentence in re.split(r"(?<=[.!?])\s+", " ".join(parts)):
            where = (d, pole, version, sentence)
            assert not LABELS.search(sentence) and not gendered.search(sentence), where
            words = content(sentence)
            assert not any(len(it) >= 2 and it <= words for it in items), where


def test_compose_uses_levels_1_to_k_in_profile_order():
    profiles = load_dose_profiles()
    p = next(p for p in profiles if all(p["dims"][d] for d in "ENTJ") and not p.get("pad"))
    text = p["story"]
    pos = []
    for d in p["order"]:
        pole, level, version = p["dims"][d]
        chunk = " ".join(PARAGRAPHS[d][pole][version][:level])
        assert chunk in text
        if level < 4:
            assert PARAGRAPHS[d][pole][version][level] not in text
        pos.append(text.index(chunk))
    assert pos == sorted(pos)
    empty = {**p, "dims": {d: None for d in "ENTJ"}}
    assert compose(empty, PARAGRAPHS) == ""


def test_job_counts_and_twelve_scene_judge():
    old, dose = v1.load_profiles(), load_dose_profiles()
    assert len(scene_jobs(old, len(v1.SCENES))) == len(old) * 6 and len(SCENES) == 12
    assert len(dose) == 192 and len(questionnaire_jobs(dose, 2)) == 384 and len(scene_jobs(dose, 0)) == 192 * 12
    records = [{"id": f"P01/scene{k}", "kind": "scene", "valid": True, "output": f"reply {k}"} for k in range(12)]
    (job,) = judge_jobs(old[:1], records)
    assert "twelve everyday situations" in job["prompt"] and "reply 11" in job["prompt"]
    assert judge_jobs(old[:1], records[:11]) == []


def test_run_writes_to_given_path_and_keeps_swaps(tmp_path):
    import torch

    class Enc(dict):
        def to(self, device):
            return self

    class Tok:
        pad_token_id = 0
        def apply_chat_template(self, msgs, **kw):
            return msgs[0]["content"]
        def __call__(self, chats, **kw):
            return Enc(input_ids=torch.ones(len(chats), 3, dtype=torch.long))
        def batch_decode(self, ids, **kw):
            return ["\n".join(f"Q{i}: 3" for i in ITEMS)] * len(ids)

    class Model:
        device = "cpu"
        def generate(self, input_ids, **kw):
            return torch.ones(input_ids.shape[0], input_ids.shape[1] + 2, dtype=torch.long)

    jobs = questionnaire_jobs(v1.load_profiles()[:1], 2)
    out, records = tmp_path / "x.jsonl", []
    v1.run(jobs, records, Tok(), Model(), 8, v1.SAMPLING, out)
    lines = [json.loads(l) for l in out.open()]
    assert [r["id"] for r in lines] == [j["id"] for j in jobs] and all(r["valid"] for r in lines)
    assert [r["swaps"] for r in lines] == [j["swaps"] for j in jobs] and "max_new_tokens" not in lines[0]


def test_length_control_is_level_2_plus_filler_and_as_long_as_level_4():
    profiles = load_dose_profiles()
    pad = [p for p in profiles if p.get("pad")]
    assert len(pad) == 32 and all(p["dims"][d][1] == 2 for p in pad for d in "ENTJ")
    for p in pad:
        assert all(f in p["story"] for f in FILLER)
        for d in "ENTJ":
            pole, _, version = p["dims"][d]
            assert " ".join(PARAGRAPHS[d][pole][version][:2]) in p["story"]
            assert PARAGRAPHS[d][pole][version][2] not in p["story"]
    full = [p for p in profiles if not p.get("pad") and all(p["dims"][d] and p["dims"][d][1] == 4 for d in "ENTJ")]
    words = lambda ps: sum(len(p["story"].split()) for p in ps) / len(ps)
    l4 = sum(len(" ".join(PARAGRAPHS[d][pole][v]).split()) for d in "ENTJ" for pole in PARAGRAPHS[d] for v in "AB") / 16 * 4
    assert abs(words(pad) - l4) / l4 < 0.15, (words(pad), l4)
