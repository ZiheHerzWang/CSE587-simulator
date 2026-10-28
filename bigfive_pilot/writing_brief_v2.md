# Writing brief, stage 3: lean paragraphs and stronger pole versions

Given to each stage 3 writer agent (one per domain) and to each checker, together with `writing_brief.md`, whose rules all still apply (behavior not labels, the banned words, no compensation clauses, normal range, no new facts, no instructions, the person). The writers never see questionnaire items or the test scenes.

## What the calibration run showed

The stage 2 run (DESIGN.md) gave each of 320 characters one step per domain, L4 L3 L2 L1 M H1 H2 H3 H4, written with the text in `paragraphs_v1/`. Each character then answered 21 everyday scenes in two to four sentences. Two judge models from different families read the replies and rated each domain as a percentile (50 = typical American adult in their twenties). A **story judge** also rated the persona text itself, with no acting step in between.

Mean scene-judge percentile per step, versions A / B, both judges pooled:

| | L4 | L3 | L2 | L1 | M | H1 | H2 | H3 | H4 |
|---|---|---|---|---|---|---|---|---|---|
| O | 26/19 | 17/28 | 29/39 | 36/31 | 39/40 | 43/57 | 56/48 | 58/62 | 75/61 |
| C | 22/25 | 17/24 | 23/30 | 35/35 | 73/68 | 87/88 | 93/91 | 95/93 | 94/95 |
| E | 16/14 | 10/15 | 15/15 | 24/16 | 28/31 | 43/54 | 64/72 | 82/80 | 82/76 |
| A | 5/6 | 6/6 | 11/10 | 22/27 | 43/38 | 74/65 | 84/76 | 85/77 | 88/84 |
| N | 19/19 | 15/25 | 23/21 | 28/22 | 42/37 | 35/60 | 89/70 | 89/88 | 92/86 |

Story judge, the same text read directly:

| | L4 | L1 | M | H1 | H4 |
|---|---|---|---|---|---|
| O | 8/9 | 40/46 | 57/50 | 66/71 | 92/92 |
| C | 7/7 | 10/10 | 33/42 | 88/79 | 95/95 |
| E | 10/11 | 17/17 | 47/45 | 78/83 | 94/95 |
| A | 7/8 | 15/27 | 46/41 | 84/81 | 93/92 |
| N | 7/7 | 11/12 | 55/48 | 66/76 | 89/91 |

What this means:
- **The default pull lives in the acting step.** The text reads as intended, but the characters drift toward the model's own default when they act. Neutral C text reads at 33-42 and is acted at 68-73. Low C text reads at 7 and is acted at about 22. Neutral E text reads at 45-47 and is acted at about 30, because the model plays people as more withdrawn than the text says.
- **The middle of the scale has holes.** From M to the first step on either side the jump is large: C goes from 35 (L1) to 70 (M), A from 40 (M) to 70 (H1), and N from about 48 (H1) to 79 (H2). No text lands in the gaps.
- **Some ends fall short.** Low C stops near 20, low N near 20 and high E near 80. O is compressed at both ends (about 20 to 68). The judges also read friendliness as Open-Mindedness: the A text moves the judged O almost as much as the O text does.

The fix is new text, never a rescaled score (DESIGN.md, "Correct the input, not the output"). Frozen text is not edited; everything here is new text in `paragraphs_v2_draft/` (SPEC D8). A mapping chosen later decides which step serves which target percentile, so **each new text should be an honest description of the person it names**. Do not exaggerate to offset the pull. The pull is measured and handled by the mapping, and the stronger versions below address it by being visible in the moment, not by being more extreme than the normal range.

## Task 1 (every domain): lean paragraphs, M- and M+

Two new steps sit between L1 and M and between M and H1:
- **M-** leans toward the low pole;
- **M+** leans toward the high pole.

Write both for versions A and B: four paragraphs, 55 to 70 words each.

- **Build on the middle paragraph of the same version** (`paragraphs_v1/<D>.json`, `mid`). Keep its situations and its three facets, and tilt how often each side happens.
  - In M+, the high-pole behavior is what usually happens and the low-pole behavior happens now and then.
  - M- is the mirror. Use the same situations, keep the lengths within 5 words of M+, and reverse the tilt.
- **Aim for a reader to place M- around the 35th percentile and M+ around the 65th.** That is a clear lean, but still a person who goes both ways.
  - Use frequency words such as "most weeks", "more often than not", "now and then" or "once in a while".
  - Do not use the pole text's devices: no "even when ...", no "people who know you have learned ...".
- Mentioning the other side is the point of a lean paragraph, so rule 2 (no compensation clauses) applies only in this sense: the paragraph must not excuse or soften its lean ("but it always gets done", "though you care").

Schema: `"lean": {"low": {"A": "...", "B": "..."}, "high": {"A": "...", "B": "..."}}`.

## Task 2 (only where named): stronger pole versions C and D

A new pole version comes in two versions, C and D. Each follows the same structure as before:
- four nested parts: 14-17, 30-40, 50-60 and 40-45 words;
- all three facets covered across parts 2 to 4.

Use everyday situations that **differ from the situations of versions A and B** (read `paragraphs_v1/<D>.json` so you can avoid them), and that differ between C and D.

What makes it stronger is **visibility, not extremity**. The A/B text is mostly private habits: dishes, mail, a room. Those habits are real, but they do not show when the character answers a roommate in a short scene, and there the model falls back on its default. In C and D:
- **Every part shows the tendency in what the person does or says in the moment, with or in front of other people.** That covers how they answer a request, a reminder, a plan, news, an invitation, a problem, or a free hour. It also covers what they say first, what they offer or skip, and how they react.
- The person still has the ordinary life of the brief: a job, friends, people they live with. Stay in the normal range of rule 3.
- Generic situations only. Writers do not see the test scenes, and the checker will replace a part that restates one.
- Part 4 still ends with how people who know the person see it.

Schema: add the versions under the existing pole keys, e.g. `"low": {"C": [4 parts], "D": [4 parts]}`. If both poles are named for your domain, high C mirrors low C and high D mirrors low D, as in the first brief.

## Per domain

- **O (Open-Mindedness).** Facets: Intellectual Curiosity, Aesthetic Sensitivity, Creative Imagination. Task 1, plus Task 2 for both poles (high C/D and low C/D, mirrored).
  - O has to show through ideas, questions about how things work, noticing how things look or sound, and proposing an unusual way to do something (high). Low O shows as sticking to the familiar option, keeping talk practical and concrete, and doing things the usual way.
  - **Keep it apart from Agreeableness:** high O is not friendlier, more interested in people's feelings or more accommodating, and low O is not ruder or more dismissive of people. The interest is in ideas, things and experiences, not in the other person.
- **C (Conscientiousness).** Facets: Organization, Productiveness, Responsibility. Task 1, plus Task 2 for the low pole (low C/D).
  - Low C must show in the moment: how the person answers a reminder or a request with a deadline, what they say they will do and then do not, what they choose when a chore and something easier compete.
- **E (Extraversion).** Facets: Sociability, Assertiveness, Energy Level. Task 1, plus Task 2 for the high pole (high C/D).
  - High E must show in the moment: who speaks first, who proposes the plan and pulls others in, how much energy and talk the person brings to an ordinary exchange.
- **A (Agreeableness).** Facets: Compassion, Respectfulness, Trust. Task 1 only.
- **N (Negative Emotionality).** Facets: Anxiety, Depression, Emotional Volatility. Task 1, plus Task 2 for the low pole (low C/D).
  - Low N must show in the moment: how the person reacts out loud to bad news, a cancelled plan, an unclear message or a setback (they shrug, say so plainly, move on to the next thing), and how quickly they are back to normal. This is the ordinary even keel of a functioning adult; do not make it indifference toward other people, which would read as low A.

## Output

Write `bigfive_pilot/paragraphs_v2_draft/<D>.json` with only the new text: `lean`, plus the new pole versions where named.

Write `bigfive_pilot/paragraphs_v2_draft/<D>_notes.md` with:
- the word counts per paragraph and part, with the cumulative counts for C and D;
- the facets each part covers;
- for M- and M+, which sentences carry the tilt;
- the self-checks: word counts by script, a grep for every banned word in `writing_brief.md`, and a check by hand for compensation clauses and new facts.

Do not run `lint.py`. It compares the text with questionnaire items, and its output would show item wording to the writer. The lead runs it afterwards and sends back any sentence it flags.
