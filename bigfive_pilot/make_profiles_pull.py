"""Write profiles_pull.json: the default-pull check for a new character model (2026-11-21, fine-tuning direction).

It is the no-preamble half of stage 2 (profiles.json): 160 profiles with every domain either unwritten (omit, the
model's default) or at one of the nine v1 steps, plus the 16 shell-only baselines. The ids are unchanged, so a new model's
curves line up profile by profile with Qwen's stage 2 run (results/calib.jsonl). Stage 2 dropped the preamble
(DECISIONS.md), so this check does not repeat that arm.
"""
import json

from prompts import HERE, load_json


def main():
    profiles = [p for p in load_json("profiles.json") if not p["preamble"]]
    (HERE / "profiles_pull.json").write_text(json.dumps(profiles, indent=1) + "\n")
    print(len(profiles), "profiles")


if __name__ == "__main__":
    main()
