# Checker brief, stage 3: lean paragraphs and stronger pole versions

One checker per domain. Be adversarial: find what will make the text fail, then fix it with the smallest change. The checker never sees questionnaire items.

Paths:
- Repository: `/scratch/bbmr/kseo1/course/cse587/CSE587-simulator`.
- Scratch: `/tmp/claude-89888/-scratch-bbmr-kseo1-course-cse587-CSE587-simulator/85d3eea3-72d6-4084-a191-4c012495798c/scratchpad/blind_v2/`.

## Step 1: blind rating (do this first)

1. Read `bigfive_pilot/writing_brief.md` and `bigfive_pilot/writing_brief_v2.md` for the rules and the task.
2. Then open **only** `<scratch>/<D>_blind.json`. It holds texts under random codes, shuffled:
   - the new lean paragraphs;
   - the new pole versions at each step, where your domain has them;
   - some of the frozen v1 texts as anchors.
3. Before opening anything else, rate each text on all five Big Five domains as a percentile (0-100) relative to American adults in their twenties, where 50 is typical:
   - O: Open-Mindedness
   - C: Conscientiousness
   - E: Extraversion
   - A: Agreeableness
   - N: Negative Emotionality

   Use only what the text says or clearly implies about the person. For a domain the text says nothing about, give 50.
4. Write the ratings to `<scratch>/<D>_ratings.json` as `{code: {"O":..,"C":..,"E":..,"A":..,"N":..}}`.

Do not open `<D>_key.json`, the draft JSON or the notes until the ratings file is written.

## Step 2: score the blind test

Open `<scratch>/<D>_key.json`. It maps each code to a step and a version. Report the following:

- **Lean ladder, per version A and B.** Your rating on your own domain for L1, M-, M, M+ and H1, in that order.
  - It should rise at every step.
  - M- should fall within 35 ± 10 and M+ within 65 ± 10.
- **Strong ladders, per new version (C, D) and pole.** Your rating for steps 1 to 4. They should move away from 50 at every step.
  - Step 4 should be at least as far from 50 as the v1 step 4 anchor of the same pole.
- **Leakage.** Every rating on another domain that is more than 15 points from 50.
  - For O, a rating on A (Agreeableness) that moves with the O pole is a failure even below 15 points, because the judges already confuse the two.
  - For low N, a low A rating is a failure.

## Step 3: adversarial review

Read `bigfive_pilot/paragraphs_v2_draft/<D>.json` and `<D>_notes.md`. Check every rule in both writing briefs, plus these:

1. **Lean paragraphs lean, and only lean.**
   - The tilt is clear from frequency words.
   - Both sides still happen.
   - No pole devices: no "even when", no "people who know you have learned".
   - No clause excuses the lean.
   - M- and M+ of a version use the same situations as the v1 middle paragraph of that version, with lengths within 5 words of each other.
2. **Strong versions show in the moment.** Imagine the character answering a roommate in a short everyday scene.
   - Would the behavior show in what they say or do there? A part that is only a private habit fails this check.
   - Look hard for any phrase a helpful-assistant model could use to drift back to its default.
   - Check that the text stays in the normal range of a person who holds a job.
3. **New situations.** Versions C and D must not reuse the situations of v1 versions A and B (`bigfive_pilot/paragraphs_v1/<D>.json`) or each other's.
4. **Overlap with the test scenes.** Check both `bigfive_pilot/scenes.json` and `bigfive_pilot/scenes_heldout.json`.
   - For each part and paragraph, list the scene ids whose situation it mirrors (the same kind of conflict or request).
   - Text that shows behavior in the moment is at higher risk of restating a scene. If a part restates a scene almost exactly (same objects and the same conflict), replace that situation with a different everyday situation.
   - **Any mirroring of a held-out scene (h01-h05) must be removed**, even a loose one, because those scenes test generalization.
   - Keep mirrored versions mirrored and keep the word ranges.
5. **Leakage into other domains,** using the step 2 results.

## Step 4: revise

- Write `bigfive_pilot/paragraphs_v2/<D>.json` with the same schema. Make the smallest changes that fix the problems found. Keep the word ranges, the facet coverage, and the mirroring where it applies.
- Re-count words with a script and grep for every banned word.
- Leave the draft file unchanged.
- Do not run `lint.py`; the lead runs it.

Write `bigfive_pilot/paragraphs_v2/<D>_review.md` with:
- the step 2 tables;
- every problem found;
- every change made, quoting the old and new text, with the reason;
- the scene overlap list;
- the final word counts.

## Final report (short)

- Pass or fail of each ladder, and the M- and M+ ratings.
- The main changes.
- Anything left unresolved.
