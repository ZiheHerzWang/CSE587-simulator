# N (Negative Emotionality): stage 3 notes

Facets: Anxiety (Anx), Depression (Dep), Emotional Volatility (Vol).
New text: `lean` (M- = `lean.low`, M+ = `lean.high`, versions A and B) and the low pole versions C and D.
All counts are from a script (`len(text.split())`) run on `N.json`.

## Task 1: lean paragraphs

| Paragraph | Words | Facets | Built on |
|---|---|---|---|
| M- A (`lean.low.A`) | 67 | Anx, Dep, Vol | `mid.A` (66 words) |
| M+ A (`lean.high.A`) | 67 | Anx, Dep, Vol | `mid.A` |
| M- B (`lean.low.B`) | 67 | Anx, Dep, Vol | `mid.B` (62 words) |
| M+ B (`lean.high.B`) | 69 | Anx, Dep, Vol | `mid.B` |

M- and M+ differ by 0 words (A) and 2 words (B). All four are within 55 to 70.

Situations are the ones in `mid`. A has the short message from work asking to talk (Anx), the rainy day off (Dep) and the sticking drawer (Vol). B has turning back to check the stove (Anx), friends' good news online (Dep) and the stalled checkout line (Vol).

**Which sentences carry the tilt.** All three sentences in each paragraph carry it. Each sentence names one facet's two reactions. The one that fits the lean gets a high-frequency word, and the other gets a low-frequency word:

- Anx sentence: "Most weeks [lean side], and now and then [other side]."
- Dep sentence: "usually" / "mostly" [lean side], "once in a while" [other side].
- Vol sentence: "most days" [lean side], "on the odd day" [other side].

M+ puts the high-N reaction (turning it over all evening, flat all day, a sharp word, feeling behind, fuming) in the frequent slot. M- puts the low-N reaction (out of your head by dinner, fine within the hour, a shrug, mood left alone, waiting it out) there. Within each version, the two paragraphs use the same situations in the same order, and only the frequency slots are swapped. There is no "even when", no "people who know you", and no clause that excuses the lean.

## Task 2: low pole, versions C and D

Every part shows the reaction out loud or in front of someone. That means what the person says, texts or does in the moment.

To keep low N from reading as low Agreeableness, the person registers the bad news plainly ("it is a shame", "it is a letdown") and keeps engaging with the other person (offers another night, asks about their week, orders for the late friend). They never brush off someone else's trouble. In part 4, the closing line admits a brief reaction ("for a minute", "within minutes") so that the person is not superhuman.

### Low C

| Part | Words | Cumulative | Facets | Situation |
|---|---|---|---|---|
| 1 | 17 | 17 | general | When something goes wrong, the voice stays level and the person moves on |
| 2 | 39 | 56 | Dep (also Vol) | A friend cancels an hour before; the person texts back that it is a shame, offers another night, and is already planning the evening |
| 3 | 57 | 113 | Anx; Vol | A friend asks whether they have heard back about something that matters: "not yet, will know soon enough," then asks about the friend's week. The bus pulls away as the two reach the stop: a laugh, a check of the next one, and the conversation resumes |
| 4 | 43 | 156 | Anx (also Dep) | Someone catches their mistake in front of a full room: says thanks, fixes it, same voice. Closing line: when plans go sideways, they sound like themselves again within minutes |

### Low D

| Part | Words | Cumulative | Facets | Situation |
|---|---|---|---|---|
| 1 | 17 | 17 | general | Bad luck and changes of plan get a shrug, then a turn to what comes next |
| 2 | 38 | 55 | Dep (also Vol) | Finds out at work that a time-off request was turned down; says plainly it is a letdown, asks about other dates, and is their usual self with coworkers at lunch |
| 3 | 55 | 110 | Anx; Vol | A friend is running late and stops answering texts: assumes a dead phone and orders for both. A grocery bag splits in the doorway in front of the person they live with and a jar breaks: a short laugh, then the broom |
| 4 | 43 | 153 | Vol, Dep | A day out goes wrong at every turn and friends start snapping at each other: the person's tone stays easy and their mood holds. Closing line: trouble shows on their face for a minute, then it is gone |

**Avoided situations.** These are the situations in `paragraphs_v1/N.json`: the short message from work asking to talk, a rainy day off, Wi-Fi dropping, a sticking drawer, replaying something said, the stove or door check, friends' good news online, the checkout line, a delayed delivery, and a free day before a hard week. C and D share no situation with them or with each other. A script compared content words: the only overlap is common words ("friend", "next", "voice", "work"), not situations.

## Self-checks

- **Word counts (script):** every part and paragraph is within its range. Lean: 67 / 67 / 67 / 69. Low C: 17 / 39 / 57 / 43, cumulative 156. Low D: 17 / 38 / 55 / 43, cumulative 153.
- **Banned words:** I parsed all 62 words from the rule 1 list in `writing_brief.md` and grepped for each with a leading word boundary and any suffix (so "calm" would also catch "calmly"). There were no hits in any paragraph or part.
- **Other greps:**
  - Compensation markers (but, though, although, still, anyway, in the end): none.
  - Instruction markers (should, make sure, must, try to): none.
  - Summary words (balanced, moderate, average, in between): none.
  - Quotation marks: none.
  - "Even when" and "People who know": these appear only in low C and low D part 4, where the structure calls for them. They do not appear in any lean paragraph.
- **Compensation clauses (by hand):** None. The lean paragraphs state both sides as frequencies, with no excuse attached ("but it passes", "though you manage"). In C and D, "it is a shame" and "it is a letdown" are what the person says out loud about the event. They show the even keel, and none of them softens it toward high N.
- **New facts (by hand):** None. There are no named people, places, relatives, pets, hobbies or past events. The objects are generic: a phone, the bus, a grocery bag, a jar, a broom. "The time off you asked for" and "a full room" are generic workplace situations that fit nurse, teacher, analyst and logistics coordinator. Nothing is gendered or romantic.
- `lint.py` was not run (per the brief).
