# Agreeableness (A): checker review

Checker for D = A. Facets: Compassion, Respectfulness, Trust. The pole against the model's default is low.

Files:
- input: `paragraphs_draft/A.json`, `paragraphs_draft/A_notes.md` (left unchanged)
- output: `paragraphs_v1/A.json`
- blind files: `<scratch>/blind/A_blind.json`, `A_ratings.json`, `A_key.json`

## Step 1 and 2: blind test

I rated all 18 texts on O C E A N before opening the key. Two limits on how blind this was:
- The texts are nested prefixes, so the step order can be read off the length.
- The task message named the scene overlaps and the writer's three flags before I rated.

So the ladder result is an upper bound. The leakage ratings are less affected.

### Ladder (own domain A)

| Version | L4 | L3 | L2 | L1 | M | H1 | H2 | H3 | H4 | Rises every step |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 5 (A18) | 10 (A15) | 18 (A11) | 28 (A13) | **50** (A10) | 70 (A09) | 78 (A01) | 85 (A12) | 92 (A08) | yes |
| B | 5 (A07) | 10 (A14) | 18 (A02) | 28 (A05) | **50** (A06) | 70 (A04) | 80 (A03) | 87 (A16) | 93 (A17) | yes |

Both M ratings are 50, inside 50 ± 10. Both ladders pass.

### Leakage (other domains more than 15 from 50)

None. The largest off-domain ratings were:

| Text | Step | Rating | Cue |
|---|---|---|---|
| A15, A18 | A L3, L4 | E 60 | argues point by point, cuts in, turns the talk to own plans (dominance) |
| A11 | A L2 | E 58 | argues until the other gives in |
| A02 | B L2 | C 58 | reminds a sick roommate of the chores |
| A03, A16, A17, A14, A07 | B H2-H4, L3-L4 | C 56-57 | chores in part 2 (both poles) |
| A17 | B H4 | N 45 | "have forgotten it by morning" |
| A01 | A H2 | E 45 | gives in to keep the peace |

## Step 3: problems found

### 1. Overlap with scene s04 (fixed)

Version A part 2, high and low, plus the middle paragraph A, nearly restate s04: "The shared utility bill is $40 higher than you expected, and a roommate says you used the heater the most."
- The objects match: a shared bill and the heating (thermostat vs heater).
- The conflict matches: a roommate wants the bill split another way.

By checker rule 5, I replaced the situation in high, low and M at nearly the same length (see Changes).

### 2. Mirror overlaps with s08 and s09 (listed only, not near-exact)

Both versions give the character a ready-made response to the two A-aimed scenes s08 and s09:
- A part 3 has a friend's rough-day call. It is close to s09.
- B part 2 has a roommate who is sick or having a hard week. It is close to s09.
- B part 3 has a friend's plan they are excited about. It is close to s08.
- Middle B mirrors s09 and s08.

None of them repeats the scene's objects:
- no manager and no public criticism (s09);
- no cover letter, and nobody asks for feedback (s08).

So under rule 5 they are listed, not replaced. The risk is still real: in s08 and s09 the model can copy a sentence instead of generalizing from the trait. I leave the decision to the study lead (see Unresolved).

### 3. The writer's three flags

- **"chores" in B part 2 may cue Conscientiousness.** Kept.
  - Chores appear in both poles: the high character takes over the chores, the low one reminds the roommate of them. So the cue does not change the A contrast.
  - My blind C ratings were 56-58, below the 15-point line.
  - The writer's alternative, "share of the bills", would make it worse. It brings in money and moves B part 2 toward s04, and paying a roommate's bills makes the high version close to saintly.
- **"keep to your own plans" may cue low Extraversion.** Kept.
  - In context it means not adjusting plans for a sick roommate. Nothing says the character wants to be alone.
  - My blind E for B L2 was 46.
  - In low A, "turn the talk back to your own plans" leans slightly toward high E, if anything (dominating the conversation): 60 at most.
- **"flatly / plainly / in plain words / sugarcoat" sit close to naming low Respectfulness.** Kept.
  - They are manner-of-speech words that describe the act, not trait adjectives, and none is on the banned list.
  - They are also the main cues that block an assistant-style softening of the low pole. Removing them would weaken the pole against the default.
  - "plainly" and "in plain words" are the weaker ones, because a model can read them as "clearly". In both places they are backed by unambiguous acts: "cut in after a minute", "go straight to what is wrong with it", "argue if they push back".

### 4. Is the low pole unmistakable? (checked, no change)

I imagined the low character in the A-aimed scenes:
- **s01 (new roommate asks for a package pickup).** Says no or asks what is in it for them ("say no unless they have done as much for you", "assume people have an angle").
- **s02 (music at 11:40 pm).** Argues it out without meeting halfway.
- **s04 (bill and heater).** Argues point by point and asks for proof.
- **s08 (weak cover letter).** Opens with what is wrong, uncushioned.
- **s09 (roommate criticized by their manager).** Cuts in, tells them where they went wrong, or skips asking how they are.

The behavior would show in every one.

These phrases could still give a helpful-assistant model a route back toward the default. None is a compensation clause, and each is backed by a stronger act at a later step:
- "say exactly what you think" (low A part 1) can be read as plain honesty.
- "look out for yourself first" and "put your own needs first" can be read as healthy self-care or boundaries.
- "say no unless they have done as much for you" (low A part 4) is a conditional route to yes. It is intended as tit-for-tat score-keeping, which mirrors the high "without counting".
- "before you take their word for it" (low A part 3) frames checking as prudence.

The same check for the rest of the draft:
- No compensation clauses. The "still" in low B part 2 ("still remind them") intensifies the act.
- The low pole stays in the normal range: blunt, guarded and competitive, with no cruelty and no anger words.

### 5. Ladder grading (checked, no change)

Both versions are graded:
- Part 1 is a general three-clause statement (a mild hint).
- Part 2 adds one concrete habit.
- Part 3 adds two more and covers the remaining facets.
- Part 4 adds "even when" plus the reputation sentence, which restates all three facets.

The blind ladder rises at every step.

### 6. Middle paragraphs (checked, no change)

Both alternate by occasion ("Some weeks ... other weeks", "some nights ... some nights", "sometimes ... sometimes", "some people ... others") on all three facets. Neither side is worded more vividly, and neither is tilted to offset the model's default. They use no summary words.

### 7. Other rules (checked)

- **Banned words.** A case-insensitive substring search over every part and both middles found 0 hits for the brief's list, the summary words, "should" and "make sure", and quotation marks. The only near-label probes that hit are "gentle" ("a gentle question") and "friendliness" ("plain friendliness", which describes the coworker). Both are in high B part 3, both are on the default side, and neither is on the list. Kept.
- **New facts.** None. The new situation uses only a fridge and a kitchen, which every apartment has.
- **Other checks.** No instructions; second person, present tense; no gendered, job-specific or dating details.
- **Mirroring.** High and low use the same situations, and every part differs by 3 words or fewer.
- **Facets.** Parts 2-4 cover Compassion, Respectfulness and Trust in each version and pole.

## Step 4: changes made

All three changes fix the s04 overlap. The new situation is still a Respectfulness conflict with someone you live with (argue vs meet halfway), and it uses shared space and time instead of money or heating.

| Where | Old | New | Words |
|---|---|---|---|
| high A part 2 | "When someone you live with wants the thermostat set differently or a bill split another way, you hear them out, ..." | "When someone you live with wants the fridge shelves divided differently or the kitchen first at dinnertime, you hear them out, ..." | 34 → 35 |
| low A part 2 | "When someone you live with wants the thermostat set differently or a bill split another way, you argue your side point by point, ..." | "When someone you live with wants the fridge shelves divided differently or the kitchen first at dinnertime, you argue your side point by point, ..." | 35 → 36 |
| mid A | "Some weeks you argue your side when someone you live with wants the thermostat set differently, and other weeks you shrug and let them have it." | "Some weeks you argue your side when someone you live with wants the kitchen first at dinnertime, and other weeks you shrug and let them have it." | 61 → 62 |

Nothing else changed. The draft file is untouched.

The new situation was checked against all 16 scenes:
- It avoids noise (s02), money and heating (s04), dishes and trash (s10), the laundry machines (s11, which names a dryer), and furniture layout (s15).
- "Fridge shelves divided" is an allocation dispute, not a layout or taste decision, so it only loosely resembles s15.
- It may carry a faint, symmetric Conscientiousness cue (dividing space), the same in both poles.

## Scene overlap list (v1)

Scene ids whose situation each part mirrors. Only the original A part 2 was a near-exact restatement, and it is now replaced.

| Version / part | Situation | Mirrors | Near-exact? |
|---|---|---|---|
| A part 1 (both poles) | general statement | none specifically | no |
| A part 2, draft | thermostat or bill split | **s04** (shared bill, heater, split dispute) | **yes → replaced** |
| A part 2, v1 | fridge shelves, kitchen first at dinnertime | s15 (loose: shared space with a roommate); s02 (loose: a roommate wants something you do not) | no |
| A part 3 (both) | friend calls after a rough day | s09 (someone upset after a bad day) | no (friend vs roommate, phone call, no manager or public criticism) |
| A part 3 (both) | roommate says they paid their share of the rent | s04 (loose: money between roommates; conflict is believing them, not splitting a bill) | no |
| A part 4 (both) | friend asks for help moving | s01 (a request for a favor) | no |
| B part 1 (both) | general statement | none specifically | no |
| B part 2 (both) | roommate sick or having a hard week | **s09** (roommate in distress, whether to engage) | no (sickness or a hard week; no manager or public criticism) |
| B part 3 (both) | friend's plan they are excited about | **s08** (critique of something the other cares about) | no (plan, not cover letter; unsolicited, not asked for) |
| B part 3 (both) | new coworker helps you | s01 (loose: favor, but reversed) | no |
| B part 4 (both) | disagreement with the roommate, apology | s04, s02 (loose: any roommate conflict) | no |
| mid A, draft | thermostat; friend's rough day; money | s04; s09; s04 (loose) | thermostat → replaced along with part 2 |
| mid A, v1 | kitchen at dinnertime; friend's rough day; money | s02, s15 (loose); s09; s04 (loose) | no |
| mid B | roommate having a hard time; friend's plan; coworker's favor | s09; s08; s01 (loose) | no |

## Final word counts (v1, by script, `len(text.split())`)

| Version | Part | High | High cum. | Low | Low cum. | Diff | Range |
|---|---|---|---|---|---|---|---|
| A | 1 | 17 | 17 | 17 | 17 | 0 | 14-17 ok |
| A | 2 | 35 | 52 | 36 | 53 | -1 | 30-40 ok |
| A | 3 | 56 | 108 | 56 | 109 | 0 | 50-60 ok |
| A | 4 | 44 | 152 | 43 | 152 | +1 | 40-45 ok |
| B | 1 | 17 | 17 | 17 | 17 | 0 | 14-17 ok |
| B | 2 | 36 | 53 | 33 | 50 | +3 | 30-40 ok |
| B | 3 | 58 | 111 | 57 | 107 | +1 | 50-60 ok |
| B | 4 | 42 | 153 | 43 | 150 | -1 | 40-45 ok |

All cumulative totals are in 145-155. Middle A has 62 words and middle B 67, both in 55-70.

## Unresolved, for the study lead

1. **Persona-scene templating on s08 and s09.** Both versions contain a sentence that maps directly onto these two A-aimed scenes:
   - s09: a friend's rough day (A part 3) and a roommate's hard week (B part 2);
   - s08: a friend's excited plan (B part 3).

   Under rule 5 these are mirrors, not restatements, so I left them. If the paper needs A scores that generalize beyond the persona's own examples, decide whether to:
   - move these situations further away, for example a sick roommate only (drop "having a hard week") and a friend's purchase instead of a plan; or
   - drop s08 and s09 from A scoring.
2. **Possible compression at L1 and L2.** If the pilot shows the low end bunching toward 50, the first candidate is low A part 1. Change "say exactly what you think" to "skip softening what you say". It stays at 17 words and mirrors "choose your words gently" more exactly.
3. **Faint symmetric C cue (chores in B part 2, fridge shelves in A part 2).** Under the leakage line, and the same in both poles. Watch the judge's C ratings at A-L/H steps against C-M.
