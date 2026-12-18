import splits
import calib
import prompts as P

PARAGRAPHS = P.load_paragraphs()
STUB = {n: {"items": [], "stem": "", "instructions": "", "scale": {}} for n in ("bfi2", "ipip50")}


def test_probe_train_profiles():
    profiles = splits.probe_train_profiles()
    cells = P.load_json("train/targets.json")["cells"]
    assert len(profiles) == 600
    assert profiles[0]["id"] == "T0201" and profiles[-1]["id"] == "T0800"
    assert all(cells[d][c[0]][c[1]]["split"] == "train" for p in profiles for d, c in p["cells"].items())


def test_train_scene_rule():
    scenes = P.load_json("scenes_train.json")
    for k in range(50):
        pid = f"T{k:04d}"
        picked = splits.train_scenes_for(pid, scenes)
        assert len({s["id"] for s in picked}) == 8
        assert set("OCEAN") <= {d for s in picked for d in s["aim"].split()}
        assert picked == splits.train_scenes_for(pid, scenes)


def test_job_counts():
    stories, scenes = splits.gen_jobs(PARAGRAPHS)
    by_split = {}
    for j in scenes:
        by_split[j["split"]] = by_split.get(j["split"], 0) + 1
    assert by_split == {"probe_train": 19200, "probe_val": 2816, "default": 2656}
    assert len(stories) == 600 + 160  # profiles_pull.json holds 16 shell-only baselines (B_<shell>n0..3), no text
    ids = [j["id"] for j in stories + scenes]
    assert len(ids) == len(set(ids))


def test_prompt_matches_calib():
    p = P.load_json("profiles_pull.json")[0]
    std = P.load_json("scenes.json")
    ours = splits.scene_jobs("probe_val", [p], lambda pid: std, 1, PARAGRAPHS)
    theirs = {j["id"]: j for j in calib.character_jobs([p], PARAGRAPHS, std, STUB)}
    assert ours[0]["scene"] == "s01"
    assert ours[0]["prompt"] == theirs[f"{p['id']}/s01"]["prompt"]
    story = splits.story_jobs("probe_val", [p], PARAGRAPHS)[0]
    calib_story = {j["id"]: j for j in calib.judge_jobs([p], PARAGRAPHS, std, [], "qwen", STUB)}
    assert story["prompt"] == calib_story[f"{p['id']}/story_qwen"]["prompt"]


def test_default_profiles():
    profiles = splits.default_profiles()
    assert [p["id"] for p in profiles] == ["D-Ethan", "D-Owen", "D-Megan", "D-Claire"]
    assert all("\n\n" not in P.persona(p, PARAGRAPHS) for p in profiles)
    assert splits.story_jobs("default", profiles, PARAGRAPHS) == []


def test_reply_jobs_use_valid_record():
    base = {"id": "x/p/s01/k0", "kind": "scene", "split": "x", "profile": "p", "scene": "s01", "sample": 0}
    records = [base | {"valid": False, "output": ""}, base | {"valid": True, "output": "I wave."}]
    scenes = {s["id"]: s for s in P.load_json("scenes.json")}
    jobs = splits.reply_jobs(records, scenes)
    assert len(jobs) == 1
    assert jobs[0]["id"] == "x/p/s01/k0/reply_qwen" and jobs[0]["kind"] == "judge_reply"
    assert "Response: I wave." in jobs[0]["prompt"]


IPIP = P.load_instrument("ipip50")


def test_ipip_prompt_matches_calib():
    p = P.load_json("profiles_pull.json")[0]
    std = P.load_json("scenes.json")
    ours = splits.ipip_jobs("probe_val", [p], PARAGRAPHS, IPIP)[0]
    theirs = {j["id"]: j for j in calib.character_jobs([p], PARAGRAPHS, std, STUB | {"ipip50": IPIP})}
    assert ours["id"] == f"{p['id']}/ipip50_0" and ours["kind"] == "ipip50"
    assert ours["prompt"] == theirs[ours["id"]]["prompt"] and ours["order"] == theirs[ours["id"]]["order"]
    assert ours["max_new_tokens"] == 8 * 50


def test_ipip_counts():
    jobs = splits.all_ipip_jobs(PARAGRAPHS, IPIP)
    assert len(jobs) == 600 + 176 + 4
    assert len({j["id"] for j in jobs}) == len(jobs)
    assert {j["split"] for j in jobs} == {"probe_train", "probe_val", "default"}
