# Agreeableness (A): stage 3 checker review

Checker for D = A. Facets: Compassion, Respectfulness, Trust. A has Task 1 only: the lean paragraphs M- (`lean.low`) and M+ (`lean.high`), versions A and B. There are no new pole versions, so the strong-ladder check and check 3 (new situations) do not apply.

Files:
- input: `paragraphs_v2_draft/A.json`, `paragraphs_v2_draft/A_notes.md` (left unchanged, md5 `ec741e1b...` before and after)
- output: `paragraphs_v2/A.json` (identical to the draft, see Step 4)
- blind files: `<scratch>/blind_v2/A_blind.json`, `A_ratings.json`, `A_key.json`

## Step 1 and 2: blind test

Before rating I read only the two writing briefs, the checker brief and `A_blind.json`. I rated all 10 texts on O C E A N, wrote `A_ratings.json`, and only then opened the key.

How blind this was:
- The task message said the file holds L1, M-, M, M+ and H1 for each version. The form gives the step away: one sentence means L1 or H1, "some weeks / sometimes" means M, and "most weeks / now and then" means a lean paragraph. So the ladder **order** is an upper bound. The **level** of M- and M+ against 35 and 65 is the informative part.
- The stage 2 table in `writing_brief_v2.md` (M acted at 43/38) was in view and could anchor the M ratings slightly low.

### Lean ladder (own domain A)

| Version | L1 | M- | M | M+ | H1 | Rises every step | M- in 35 ± 10 | M+ in 65 ± 10 |
|---|---|---|---|---|---|---|---|---|
| A | 20 (T500) | **31** (T781) | 48 (T685) | **67** (T750) | 80 (T727) | yes | yes | yes |
| B | 17 (T111) | **30** (T576) | 46 (T493) | **65** (T788) | 78 (T832) | yes | yes | yes |

Both ladders pass. The gaps are even: L1 to M- is 11-13 points, M- to M 16-17, M to M+ 19, and M+ to H1 13.

### Strong ladders

Not applicable (no versions C and D for A).

### Leakage (other domains more than 15 from 50)

None. The largest off-domain ratings:

| Text | Step | Rating | Cue |
|---|---|---|---|
| T111, T500 | L1 B, L1 A | E 56 | "say hard things flatly", "say exactly what you think" (directness read as assertiveness) |
| T781, T576 | M- A, M- B | E 53 | "argue your side", "point out what is wrong with it" |
| T750, T788 | M+ A, M+ B | E 47 | "shrug and let them have it", "keep your doubts to yourself" (yielding) |
| T111, T576 | L1 B, M- B | N 52 | "wonder what they want / are really after" |

Every one is within 6 points of 50. The O-specific and low-N-specific failure rules do not apply to A.

## Step 3: adversarial review

### Check 1: lean paragraphs lean, and only lean

| Rule | Result |
|---|---|
| Tilt clear from frequency words | Pass. Every sentence states a majority behavior first and a minority behavior second. A: "Most weeks ... now and then", "more often than not ... once in a while", "most people ... a few". B: "Most weeks ... now and then", "mostly ... once in a while", "usually ... occasionally". No facet stays at 50/50. |
| Both sides still happen | Pass. Each sentence names both behaviors. |
| No pole devices | Pass. A grep found no "even when", "even if", "have learned", "who know you", "friends say" or "people say". |
| No clause excuses the lean | Pass. The minority behavior is joined by "and" and given only as a frequency. A grep found no but / though / although / still / always / never / in the end / anyway. |
| Same situations as the v1 middle paragraph | Pass. A: kitchen first at dinnertime, a friend's rough-day call, people's word about money. B: a roommate's hard time, a friend's plan, a new coworker's favor. Both use the mid's order and facets. |
| M- and M+ lengths within 5 words | Pass. 68 / 68 in both versions (difference 0). |
| Mirroring | Exact. In each sentence M- and M+ use the same words and swap only the two behaviors. The only difference is the pronoun order in B sentence 1 ("your roommate is" / "they are"). |
| 55 to 70 words | Pass. All four are 68. |

### Check 2: strong versions show in the moment

Not applicable to the pole text. One related point for the lean text: in M- the minority clauses ("now and then you check on them", "once in a while you listen for an hour", "take a few at their word", "occasionally gets a simple thanks") give a helpful-assistant model an easy route back to its default in a scene. That is how a lean paragraph is meant to work, and the brief says not to exaggerate to offset the pull. So no change; the mapping handles it.

### Check 3: new situations

Not applicable.

### Check 4: overlap with the test scenes

I checked all 16 scenes in `scenes.json` and all 5 in `scenes_heldout.json`. The situations come from the frozen mids, so the mirrors are the same ones the v1 review listed for the mids. Under check 1 the lean paragraphs must keep those situations. None restates a scene almost exactly, so none was replaced (see the table below).

**Held-out scenes h01-h05: no mirroring.** The only one with a link is h04 (a near-stranger at your door who says they live two floors up and asks to use your phone). I checked the two Trust sentences against it:
- **B sentence 3 (a new coworker's favor).** Here the near-stranger helps you unasked, at work, and the question is whether you take the help at face value. In h04 a stranger asks *you* for help and to hand over a possession, and the question is whether to believe their story. The direction of the favor, the request, the setting and the object all differ. Only the facet (Trust) is shared.
- **A sentence 3 (people's word about money).** No stranger, no request and no possession is lent.

The other held-out scenes are unrelated: an article on memory (h01), choosing an insurance plan (h02; "plan" there is not a friend's plan), small talk at a bus stop (h03), and a doctor's voicemail (h05).

### Check 5: leakage

None (see the Step 2 table).

### Other rules in both briefs

- **Banned words.** I parsed the 62 words of the rule 1 list from `writing_brief.md` with a script. A whole-word-plus-stem grep (case-insensitive) over all four paragraphs found 0 hits. Also 0 hits for the summary words (balanced, moderate, average, in between), for "should" / "make sure", for quotation marks, and for the near-label probes gentle, friendl-, nice and care.
- **New facts.** None. Only generic roles appear (someone you live with, your roommate, a friend, a new coworker, people) and generic things (the kitchen at dinnertime, money, a plan, a favor).
- **Instructions.** None. Second person, present tense, no lists.
- **The person.** No job-specific, gendered or dating details.
- **Normal range.** M- is a guarded, argumentative person who is still sometimes attentive. Nothing reaches cruelty.

### Problems found

No problem needs a text change. Minor observations, all kept:

1. **"Most weeks ... when your roommate is having a hard time"** (B sentence 1, both leans). A careless reader could take it to mean the roommate has a hard time most weeks, which would be a new fact. Grammatically it is a conditional habit ("in most weeks, when they are having a hard time, you ..."). It does not say how often the roommate struggles, and the frozen mid already says "Some weeks ... when they are having a hard time". Kept.
   - Fallback if the lead wants it: "When your roommate is having a hard time, more often than not you stick to your own plans and now and then check on them." This is 24 words, the same length, and the M+ mirror swaps the two behaviors.
2. **"occasionally gets a simple thanks"** (M- B). Read alone, it could suggest the M- person rarely says thank you at all (Respectfulness) rather than rarely taking a favor at face value (Trust). The contrast with "makes you wonder what they want" fixes the intended reading, and either reading points the same way (low A). My blind rating of 30 is inside the target range. Kept.
3. **Each paragraph ends on its minority behavior** (M- ends with "take a few at their word" / "a simple thanks"). Recency could soften the tilt slightly. The order is symmetric between M- and M+, it matches the frequency structure, and the blind levels pass. Kept.
4. **"About money,"** (A sentence 3) is a slightly abrupt opening, inherited from the mid's "about money". It is clear enough in context. Kept.
5. **Inherited s08 / s09 templating.** This is the same issue as v1 Unresolved item 1. B sentence 2 (a friend's plan) mirrors s08. A sentence 2 (a friend's rough-day call) and B sentence 1 (a roommate's hard time) mirror s09. It cannot be fixed here without breaking the rule that the lean text uses the mid's situations. See Unresolved.

## Step 4: changes made

None. `paragraphs_v2/A.json` is a byte-identical copy of `paragraphs_v2_draft/A.json`; the md5 sums match. The draft passed every check, and the blind levels landed at 30-31 and 65-67. Any edit would only add untested text.

## Scene overlap list (lean paragraphs, M- and M+ alike)

| Version / sentence | Situation | Mirrors | Near-exact? | Held-out? |
|---|---|---|---|---|
| A 1 | someone you live with wants the kitchen first at dinnertime (argue vs shrug) | s02 (loose: a housemate wants something you do not); s15 (loose: shared space with a roommate) | no | none |
| A 2 | a friend calls after a rough day (listen an hour vs five minutes) | **s09** (someone upset after a bad day) | no (friend, phone call; no manager or public criticism) | none |
| A 3 | people's word about money (take at their word vs double-check) | s04 (loose: believing or checking a roommate's money claim) | no (no bill, heater or split) | none (h04 checked: no stranger, no request) |
| B 1 | roommate having a hard time (check on them vs own plans) | **s09** (roommate in distress, whether to engage) | no (no manager, criticism or coming home upset) | none |
| B 2 | a friend tells you about a plan (doubts kept vs pointed out) | **s08** (critiquing something the other cares about) | no (plan, not cover letter; feedback not requested) | none |
| B 3 | a new coworker's favor (simple thanks vs wondering what they want) | s01 (loose: a favor from a new acquaintance, reversed direction) | no | none (h04 checked: reversed direction, no request, work not home) |

## Final word counts (by script, `len(text.split())`)

| Paragraph | Words | Per sentence | M+ minus M- | Range 55-70 |
|---|---|---|---|---|
| M- A (`lean.low.A`) | 68 | 28 / 27 / 13 | 0 | ok |
| M+ A (`lean.high.A`) | 68 | 28 / 27 / 13 | | ok |
| M- B (`lean.low.B`) | 68 | 24 / 27 / 17 | 0 | ok |
| M+ B (`lean.high.B`) | 68 | 24 / 27 / 17 | | ok |

For reference, the frozen mids are 62 (A) and 67 (B). A regex count that splits "double-check" gives 69 for version A.

## Unresolved, for the study lead

1. **s08 / s09 templating (carried over from v1).** The lean paragraphs keep the mid's rough-day call, roommate's hard time and friend's plan, as check 1 requires. So at M-, M and M+ the A-aimed scenes s08 and s09 can still be answered by copying a sentence. If A must generalize beyond the persona's own examples, the options are the same as at v1: move those situations in all of the frozen A text at once (a new version), or give s08 and s09 less weight in A scoring.
2. **Acted level of M- and M+.** The brief targets the *read* level. In the stage 2 tables, A text near the middle was acted close to how it reads: L1 read 15/27 and acted 22/27; M read 46/41 and acted 43/38. So M- and M+ may land near their read levels. Any gap that does appear belongs to the mapping, not to this text.
3. **lint.py** was not run, as the brief says. Most of the wording is copied from the frozen mids, so a flagged sentence here was probably flagged in `paragraphs_v1/A.json` `mid` too.
