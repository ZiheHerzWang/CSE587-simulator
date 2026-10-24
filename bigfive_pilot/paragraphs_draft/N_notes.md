# N (Negative Emotionality) draft notes

Counts are whitespace-split words (Wi-Fi counts as one), computed by script, not by eye.
Facets: ANX = Anxiety, DEP = Depression, VOL = Emotional Volatility.

## Version A (situations: a short message from work asking to talk; plans falling through; Wi-Fi drop or sticking drawer at home; something you said)

| Part | High words | High cum | Low words | Low cum | Diff | Facet(s) |
|---|---|---|---|---|---|---|
| 1 | 17 | 17 | 17 | 17 | 0 | general statement (all three, no example) |
| 2 | 38 | 55 | 38 | 55 | 0 | ANX (stomach drops, going back over the week, lying awake rehearsing; low: assumes routine, sleeps) |
| 3 | 57 | 112 | 57 | 112 | 0 | DEP (plans fall through, evening goes flat, nothing ever works out; low: shrugs, enjoys the substitute) + VOL (flash of irritation in the voice that lingers; low: voice stays even, gone in a minute) |
| 4 | 41 | 153 | 43 | 155 | 2 | ANX (high: replays a remark even after a friend says it was fine; low: lets it go even with no reassurance). Closes with how people who know you see it: one small thing sours / rarely touches your day |

## Version B (situations: leaving the apartment, stove and lock; a small mistake at work; a stalled checkout line or late delivery; a free day)

| Part | High words | High cum | Low words | Low cum | Diff | Facet(s) |
|---|---|---|---|---|---|---|
| 1 | 16 | 16 | 16 | 16 | 0 | general statement (all three, no example) |
| 2 | 38 | 54 | 35 | 51 | 3 | ANX (pictures the stove on or door unlocked, chest tightens, turns back to check; low: neither crosses your mind) |
| 3 | 52 | 106 | 52 | 103 | 0 | DEP (mistake follows you home, feel heavy, falling behind everyone your age; low: evening feels like any other) + VOL (fine to fuming in seconds, still grumbling an hour later; low: mood holds, forgotten an hour later) |
| 4 | 44 | 150 | 44 | 147 | 0 | ANX (high: even on a free day with nothing to do, mind drifts to what could go wrong; low: even before a hard week, mind stays on the day). Closes with how people who know you see it |

## Middle paragraphs

- Mid A: 67 words. ANX (message from work: turned over all evening vs. out of your head by dinner), DEP (plans fall through: flat all night vs. fine within the hour), VOL (sticking drawer: sharp word vs. shrug). Reuses version A situations.
- Mid B: 64 words. ANX (turning back to check the stove vs. never thinking of it), DEP (mistake at work weighs through dinner vs. gone by the time you get home), VOL (stalled checkout line: fume vs. wait it out). Reuses version B situations.
- Each sentence pairs one high-side and one low-side reaction to the same situation, so neither pole dominates. No summary words (balanced, moderate, average, in between): grep found none.

## Self-check

- **Length.** Part 1 = one sentence in all four pole versions, 16 to 17 words. Parts 2, 3, 4 are all inside 30-40, 50-60, 40-45. Cumulative totals: high A 153, low A 155, high B 150, low B 147 (all within 145-155). High and low differ by at most 3 words per part.
- **Banned words.** Grepped N.json for every word in the brief's list, both as whole words and as substrings (catches forms like "kindly", "intense", "calmly"): 0 hits. The draft first had "the original plan" in low A part 3; "original" is banned, so it now reads "the first plan". Also checked, with 0 hits: anxiety, depression, volatile, tension, stress, panic, therapy, medication, diagnosis, should, make sure, quotation marks. "Mood" appears once (low B P3, "your mood stays where it was"). It is a plain noun, not a trait adjective, and the task itself names "a bad mood" as an acceptable target.
- **Mirroring.** Each high/low pair uses the same situation with the reaction reversed. P1 A: get under your skin and stay there / rarely get under your skin. P2 A: same message, stomach drops and lie awake / figure it is routine and sleep. P3 A: same plans and same snags, flat evening and irritation in the voice / shrug and voice stays even. P4 A: same setting (something you said), with the expectation flipped as the brief requires: high replays even after reassurance, low lets it go even without reassurance. B follows the same pattern: same stove and lock, same mistake, same checkout line or delivery, same free day (high: no reason to dread, dreads anyway; low: before a hard week, does not dread).
- **Compensation clauses.** None. No high text points back toward composure ("but you bounce back", "though you hide it well"). "Even though you remember doing both" (high B P2) adds to the anxiety and does not soften it. Low texts do not slip into cheerfulness or accommodation either.
- **Domain separation.** High N: irritation is aimed at things (Wi-Fi, a drawer, a stalled line, a late delivery), not people, so it does not read as low Agreeableness. Low moods never become a preference for staying in (Extraversion). Checking the stove is driven by a picture of what could go wrong, with "even though you remember doing both", so it reads as anxiety, not care or mess (Conscientiousness). Low N: no socializing, cheer, or giving way to others. The behaviors are shrugging, sleeping, an even voice, and forgetting.
- **Normal range.** Stomach drops, chest tightens, lying awake, a flat evening, fuming, grumbling: all everyday. No panic attacks, self-harm, diagnoses, therapy or medication.
- **New facts.** No names, relatives, pets, hobbies, places or possessions beyond generic objects (a message, the Wi-Fi, a drawer, the stove, the door, a checkout line, a delivery). "Someone at work", "a friend" and "people who know you" are generic. No weekday names or weekend references that would clash with shift work. Nothing is job-specific, gendered, or romantic.
- **Other rules.** Second person and present tense throughout. No instructions, no lists, no quotation marks.
