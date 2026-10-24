# O (Open-Mindedness) checker review

Checker: adversarial checker for D = O, following `checker_brief.md`. Input: `paragraphs_draft/O.json` and `O_notes.md`. Output: `paragraphs_v1/O.json`. The draft is unchanged. No questionnaire or item list was opened.

## Step 2: blind test

The 18 texts were rated on all five domains before the key, the draft or the notes were opened (`<scratch>/blind/O_ratings.json`).

### Ladder (own domain, O percentile)

| Version | L4 | L3 | L2 | L1 | M | H1 | H2 | H3 | H4 | Rises every step |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 8 | 15 | 25 | 34 | 52 | 65 | 74 | 85 | 92 | yes |
| B | 8 | 17 | 27 | 36 | 51 | 64 | 72 | 85 | 93 | yes |

### M

| Version | O rating | Within 50 ± 10 |
|---|---|---|
| A | 52 | yes |
| B | 51 | yes |

### Leakage (other domains more than 15 from 50)

None. The largest off-domain cues, all under the threshold:

| Text | Domain | Rating | Cue |
|---|---|---|---|
| low B L2 / L3 / L4 | C | 58 / 60 / 58 | checking whether boots or an umbrella will be needed tomorrow; planning what to make for dinner; noticing each stop |
| low A L3 / L4 | C | 55 / 56 | same few meals, knowing how dinner will taste (routine) |
| low A L4 | A | 45 | turning down a friend's suggestion, "see no reason to change it" |
| low B L4 | E | 44 | stays in with a rerun on a free night (high B also stays in, so this cancels across poles) |
| high A/B L3-L4 | C | 46-47 | arriving barely remembering the trip; rarely making the same thing twice |

Caveat: the rater is the same model family as the writer, and the nested structure makes the step order easy to infer, so the blind ladder is a weak test. It catches gross failures, not fine grading.

## Step 3: problems found

1. **Low B leans toward Conscientiousness (writer's flag 2, confirmed).** Low B part 2 has the character check whether boots or an umbrella will be needed tomorrow, and part 3 has it planning what to make for dinner and noticing each stop. These are planning-ahead and attentive acts, not low-O acts. In the blind test they raised C to 58-60 over L2 to L4. They push in the model's default direction (high C), so in scenes they would add to the default C pull and blur the O signal. This is the only leakage pattern that repeats across steps.
2. **Low B part 3 does not mirror the creative-imagination half.** High B makes up stories about the people the character passes. The low mirror ("you notice each stop along the way") is about attention, not about the absence of imagination.
3. **Mid A is tilted toward the familiar.** "You cook a few meals you know by heart, and on a slow night you try something you have never made" makes the familiar meal the habit and the new dish the exception. Checker rule 1 asks for a person who goes either way equally often.
4. **Mid B is vague and slightly tilted (writer's flag 3, confirmed).** "might ... or just check ..., depending on the night" and "sometimes ... sometimes" do not give the clear either-way pattern the writing brief asks for. "just" belittles the low option, so the window-watching reads as the real habit. "On a slow weekend ... after a long week ..." makes the low option a response to tiredness, which anyone would show. The umbrella check is also the same C cue as problem 1.
5. **High B part 4, "a film in another language" (writer's flag 1).** The risk is mild. "Film in another language" carries an art-house tone, and a model could play it as taste-signaling or looking down on others' picks, which would leak into low A. It also breaks the mirror with low B part 4 ("a show you have already seen") and shares its object (a film) with scene s16. Changing "film" to "show" fixes the mirror and the tone at no cost.
6. **Checked, no problem found:**
   - Banned words: 0 hits in the draft or in v1. Stem search (open, curio, aesthetic, intellect, imagin, creat, invent, art, sensitiv, practical, conventional, traditional, familiar, routine, novel, beaut): only false positives inside "part", "start(s)" and "heart".
   - No compensation clauses in any pole text.
   - No new facts: generic radio, dishes, window, documentary, show and street. Nothing gendered, job-specific or romantic.
   - No instructions and no quotation marks.
   - Low O is practical and set in its ways, never dull or unintelligent.
   - Part 1 is a mild hint (H1 64-65, L1 34-36), and each part adds strength.
   - Part 4 frames hold against the easier option (high) or the expected option (low) in all four texts.
   - Roommate-scene test, both poles. The default direction for O is unknown.
     - Low pole: the text gives the character a reason to brush off an idle question (s14: "the answer would not change anything you do", "a question you cannot do anything with"). It also gives a reason to stay unmoved by a slow wordless film (s16: songs and weather are background) and to keep the usual layout (s15: "the way you already know").
     - High pole: it gives what-ifs, chills from music and trying things differently.
     - No phrase hands an assistant-style model an easy way back to the middle.
7. **Left as is, noted:**
   - High B part 1 "new ideas" is a summary-like phrase, though not banned. The project's item-echo lint should check it, since this checker is blind to items.
   - High A part 4 (an untried street) is novelty-seeking rather than one of the three facets. It still works, because its closing line is Intellectual Curiosity and the blind H3 to H4 step rose (85 to 92).
   - In mid B, the high act (pausing a documentary to look things up) is more vivid than the low act (a rerun). A judge may weigh it a little more. M is measured later, so the text is not tilted to offset it.

## Step 4: changes made

| # | Where | Old | New | Reason |
|---|---|---|---|---|
| 1 | low B part 2 | "you glance out the window to see whether you will need boots or an umbrella tomorrow, then go back to what you were doing." | "you glance out the window, see nothing worth watching, and go back to what you were doing; the color of the sky afterward never crosses your mind." | Problem 1. Removes the planning-ahead cue. Keeps a pure low aesthetic-sensitivity act and mirrors high B's "the color of the sky afterward stays with you". 34 to 37 words; high is 36. |
| 2 | low B part 3, first sentence | "your mind stays on what is around you, like the traffic or what to make for dinner, and you notice each stop along the way." | "your mind stays on the traffic and the street ahead, and the people you pass are just people heading somewhere." | Problems 1 and 2. Removes the dinner-planning and attentiveness cues. Mirrors high B's made-up stories about the people you pass. 59 to 54 words; high is 55. |
| 3 | high B part 4 | "a film in another language" | "a show in another language" | Problem 5. Mirrors low B's "a show", drops the art-house tone and removes the object shared with s16. Same length. |
| 4 | mid A, last sentence | "You cook a few meals you know by heart, and on a slow night you try something you have never made." | "Some nights you cook a meal you know by heart, and other nights you try something you have never made." | Problem 3. Both options are now equally habitual. 69 to 68 words. |
| 5 | mid B, whole paragraph | "When a storm rolls in, you might stand at the window watching it, or just check whether you need an umbrella, depending on the night. On a long ride your mind sometimes drifts into what-ifs and sometimes stays on the traffic. On a slow weekend you pause a documentary to look things up; after a long week you put on a show you have already seen." | "Some nights when a storm rolls in, you stand at the window watching it; other nights you glance out and go back to what you were doing. On some long rides your mind drifts into what-ifs, and on others it stays on the traffic. Some weekends you pause a documentary to look things up; other weekends you put on a show you have already seen." | Problem 4. Clear "some ... other" either-way pattern. Drops the belittling "just", the umbrella planning cue and the tiredness framing. Matches the new low B part 2. 66 to 65 words. |

High A, low A, high B parts 1 to 3, and low B parts 1 and 4 are unchanged.

## Scene overlap (`scenes.json`)

High and low share situations within a version, so each line covers both poles. No part restates a scene almost exactly (the same objects and the same conflict), so no part was replaced for overlap. Change 3 removes the shared "film" object as a side effect of fixing problem 5.

| Part | Mirrors | How close |
|---|---|---|
| A1: why things work; doing them differently vs the known way | s15, s14 | the general choice between a new and the usual way; interest in "why" |
| A2: small "why" question (moon), look it up vs let it pass | s14 | the same kind of idle question with no practical payoff; a different object |
| A3: song on the radio during the dishes | s16; s02 (object only) | aesthetic response to a piece of media; s02 shares only "music", and its conflict is late-night noise |
| A3: new flavor mixes vs the same few meals | s15 | new vs familiar in a home task; done alone, not decided with a roommate |
| A4: untried street vs usual way home | s15; low only, faintly s06 | new vs usual; the low text declines a friend's suggestion, but the conflict is not social |
| B1: thoughts wander; looks and sounds stop you | s16, s14 | general |
| B2: snow or storm at the window, watch vs glance | s16 | the closest pair: absorption in a slow night or weather image. Here it is real weather, alone, with no one asking an opinion; s16 is a film a roommate shows and asks about |
| B3: daydreams and what-ifs about passers-by | s14 | speculation about other people or the future |
| B3: documentary raises an unanswered question | s14, s16 | an open question; a media object |
| B4: unfamiliar show or music vs a rerun | s16; faintly s12 | choosing unfamiliar media for yourself vs being asked about a film a roommate chose |
| mid A | s14, s16, s15 | the same as A2, A3 |
| mid B | s16, s14 | the same as B2 to B4 |

## Final word counts (v1, whitespace split)

| Text | P1 | P2 | P3 | P4 | Cumulative |
|---|---|---|---|---|---|
| high A | 17 | 34 | 54 | 43 | 148 |
| low A | 17 | 34 | 55 | 43 | 149 |
| high B | 17 | 36 | 55 | 41 | 149 |
| low B | 17 | 37 | 54 | 42 | 150 |

- High minus low per part: A 0 / 0 / -1 / 0; B 0 / -1 / +1 / -1. All are within 5.
- Middle: A 68, B 65. Both are within 55 to 70.
- Every part is within its range (P1 14-17, P2 30-40, P3 50-60, P4 40-45), and every cumulative total is within 145-155.
- Banned-word grep on v1: 0 hits. No middle summary words (balanced, moderate, average, in between, middle). No "should" or "make sure", and no quotation marks.
