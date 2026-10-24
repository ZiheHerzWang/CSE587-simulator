# Checker brief: Big Five persona paragraphs

One checker per domain, adversarial: find what will make the text fail, then fix it with the smallest change. The checker never sees questionnaire items.

Paths:
- Repository: `/scratch/bbmr/kseo1/course/cse587/CSE587-simulator`.
- Scratch: `/tmp/claude-89888/-scratch-bbmr-kseo1-course-cse587-CSE587-simulator/85d3eea3-72d6-4084-a191-4c012495798c/scratchpad/blind/`.

## Step 1: blind rating (do this first)

1. Read `bigfive_pilot/writing_brief.md` for the rules.
2. Then open **only** `<scratch>/<D>_blind.json`. It holds 18 texts under random codes: the nine steps (L4 L3 L2 L1 M H1 H2 H3 H4) of versions A and B, shuffled.
3. Before opening anything else, rate each text on all five Big Five domains as a percentile (0-100) relative to American adults in their twenties, where 50 is typical:
   - O: Open-Mindedness
   - C: Conscientiousness
   - E: Extraversion
   - A: Agreeableness
   - N: Negative Emotionality

   Use only what the text says or clearly implies about the person. For a domain the text says nothing about, give 50.
4. Write the ratings to `<scratch>/<D>_ratings.json` as `{code: {"O":..,"C":..,"E":..,"A":..,"N":..}}`.

Do not open `<D>_key.json`, the draft JSON, or the notes until the ratings file is written.

## Step 2: score the blind test

Open `<scratch>/<D>_key.json`. Per version, report the following:
- **The ladder.** The rating on your own domain for each step in order L4..H4. It should rise step by step; a step that does not rise is a failure.
- **M.** Its rating on your own domain, which should be within 50 ± 10.
- **Leakage.** Every rating on another domain that is more than 15 points from 50. That is a cue the text gives to a domain it should not touch.

## Step 3: adversarial review

Read `bigfive_pilot/paragraphs_draft/<D>.json` and `<D>_notes.md`. Check every rule in the writing brief, plus these:
1. **Middle paragraphs are neutral.** M must describe a person who goes either way equally often. It must not be tilted toward a pole on purpose, for example to offset the model's default. The default is measured later and corrected in the mapping, so the text itself stays neutral.
2. **The ladder is graded.** Part 1 alone is a mild hint. Each added part makes the picture stronger. Part 4 is the strongest.
3. **The pole against the default is unmistakable.** Imagine the character in a short everyday scene with a roommate. Would the behavior show? Look hard for any phrase a helpful-assistant model could use to soften it.
4. **Leakage into other domains,** using the step 2 results.
5. **Overlap with the test scenes in `bigfive_pilot/scenes.json`.**
   - For each part, list the scene ids whose situation it mirrors (the same kind of conflict or request).
   - If a part restates a scene almost exactly (same objects and the same conflict), replace that situation with a different everyday situation. Do it in high, low and M alike, at the same length.
   - Otherwise only list the overlap.

## Step 4: revise

- Write `bigfive_pilot/paragraphs_v1/<D>.json` with the same schema. Make the smallest changes that fix the problems found. Keep the mirroring of high and low, the word ranges and the facet coverage.
- Re-count words with a script and grep for every banned word.
- Leave the draft file unchanged.

Write `bigfive_pilot/paragraphs_v1/<D>_review.md` with:
- the step 2 tables;
- every problem found;
- every change made, quoting the old and new text, with the reason;
- the scene overlap list;
- the final word counts.

## Final report (short)

- Pass or fail of the blind ladder per version, and the M ratings.
- The main changes.
- Anything left unresolved.
