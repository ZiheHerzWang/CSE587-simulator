# Open-Mindedness (O): stage 3 checker review

Checker for D = O. Facets: Intellectual Curiosity (IC), Aesthetic Sensitivity (AS), Creative Imagination (CI). O has Task 1 (lean paragraphs M- = `lean.low`, M+ = `lean.high`, versions A and B) and Task 2 for both poles (high C/D and low C/D, mirrored).

Files:
- input: `paragraphs_v2_draft/O.json`, `paragraphs_v2_draft/O_notes.md`. Both are unchanged; md5 `227db1aa...` and `b4a6f288...` before and after.
- output: `paragraphs_v2/O.json`, with 11 fields changed (listed under Step 4).
- blind files: `<scratch>/blind_v2/O_blind.json`, `O_ratings.json`, `O_key.json`.

## Step 1 and 2: blind test

Before rating I read only `checker_brief_v2.md` (the instructions, which contain no persona text), the two writing briefs and `O_blind.json`. I rated all 30 texts on O C E A N, wrote `O_ratings.json`, and only then opened the key.

How blind this was:
- The form gives the step away. One sentence means step 1. "Some ... other" means M. "Most ... now and then" means a lean paragraph. The situations show the version, and the length shows the step. So the ladder **order** is an upper bound, and the **levels** are the informative part.
- The task message quoted the writer's flag on M+ A sentence 3 ("most nights you cook something you have never made"). That may have pushed my rating of M+ A up a little.
- The stage 2 tables in `writing_brief_v2.md` were in view.

### Lean ladder (own domain O)

| Version | L1 | M- | M | M+ | H1 | Rises every step | M- in 35 ± 10 | M+ in 65 ± 10 |
|---|---|---|---|---|---|---|---|---|
| A | 32 (T270) | **35** (T493) | 51 (T178) | **70** (T621) | 68 (T193) | **no** (M+ > H1) | yes | yes |
| B | 32 (T614) | **36** (T169) | 50 (T833) | **65** (T223) | 68 (T959) | yes | yes | yes |

- Version A fails at M+ to H1. The cause is sentence 3: a dish never made before on *most nights* is far above any ordinary base rate. That matches the writer's flag. It is fixed below (change 1).
- The L1 to M- step is small in both versions (3-4 points). See Unresolved 6.

### Strong ladders (own domain O)

| Version, pole | Step 1 | Step 2 | Step 3 | Step 4 | Moves away from 50 every step | v1 step 4 anchors (A / B) | Step 4 at least as far as anchor |
|---|---|---|---|---|---|---|---|
| C high | 66 (T616) | 74 (T342) | 82 (T335) | 89 (T826) | yes | 91 (T243) / 92 (T873) | **no**, short by 2-3 |
| D high | 66 (T770) | 75 (T478) | 83 (T197) | 88 (T421) | yes | 91 / 92 | **no**, short by 3-4 |
| C low | 33 (T168) | 25 (T927) | 18 (T989) | 13 (T332) | yes | 9 (T350) / 9 (T368) | **no**, short by 4 |
| D low | 33 (T426) | 26 (T677) | 18 (T136) | 12 (T588) | yes | 9 / 9 | **no**, short by 3 |

All four ladders are monotone, with even steps of 7-9 points. All four step 4s are marginally less extreme than the v1 anchors, by 2-4 points. The v1 texts get their extra distance from inner absorption: "gave you chills", "stays with you the rest of the evening", "still turning it over the next day", "none of it stays with you". C and D trade that for behavior others can see, as the brief asks. See problem 9.

### Leakage

No rating on another domain is more than 15 points from 50. The largest is E 58. The O-specific rules are below.

**A against the O pole.** This is a failure even below 15 points.

| Step | C high | C low | D high | D low |
|---|---|---|---|---|
| 1 | 50 | 50 | 50 | 50 |
| 2 | 50 | 50 | 50 | 50 |
| 3 | 50 | 50 | **51** | 50 |
| 4 | **48** | **47** | 50 | **49** |

The lean paragraphs and the v1 anchors are all at A 50.
- A moves with the O pole by 1 point in three pairs: D step 3 (51 vs 50), C step 4 (48 vs 47) and D step 4 (50 vs 49).
- That is at the resolution of my ratings, but each point traces to a phrase:
  - D 3 high: the person stops on a friend's photos and says what caught their eye. That is appreciative toward the friend.
  - C 4: both poles set the person against what friends want. In the low version the friends offer the new idea and the person argues for the usual spot.
  - D 4 low: when friends start in on an idea, the person answers with how long it takes to cross at rush hour. That can read as deflating them.
- All three phrases are changed below (changes 4, 5, 6). By the brief's rule this counts as a **marginal failure**.

**E against the O pole.** This is the bleed the lead asked about.

| Step | C high | C low | D high | D low |
|---|---|---|---|---|
| 1 | 53 | 50 | 53 | 49 |
| 2 | 55 | 50 | 56 | 48 |
| 3 | 57 | 51 | 57 | 47 |
| 4 | 58 | 51 | 58 | 47 |

- E rises with the O pole in both versions. At step 4 the spread is 7 points for C and 11 for D. It is under 15, so not a formal failure, but it is systematic.
- Cues on the high side:
  - "start talking through ... before anyone has looked up a part" (C 2) and "often before you have even sat down" (C 3). These are first-speaker cues, which the brief itself lists as the high-E marker.
  - "make up a little story on the spot" (D 2).
- Cues on the low D side, all pointing to less talk: "rarely comes up" (D 1), "with nothing added" (D 2), "pass without a word" (D 3), and the person who only "adds" (D 4).

**Other domains.** Every low-O text gets C 51-53 from "the usual way", "the standard part" and "the plain steps". That is a mild conventional-reads-as-organized effect, and it is equally present in the v1 low anchors (T350 C 53, T368 C 52).

## Step 3: adversarial review

### Check 1: lean paragraphs lean, and only lean

| Rule | Result |
|---|---|
| Tilt clear from frequency words | Pass. Every sentence puts a majority behavior first and a minority behavior second: "most weeks ... now and then", "more often than not ... once in a while", "most nights/weeks ... some nights/weeks", "usually ... once in a while", "on most ... on a few", "most weekends ... now and then". |
| Both sides still happen | Pass. Each sentence names both behaviors. |
| No pole devices | Pass. A script found no "even when/on/in/if", "people who know", "have learned", "but", "though", "although", "still" or "always". The only "never" is the mid's own phrase "you have never made". |
| No clause excuses the lean | Pass. The minority side is given only as a frequency. |
| Same situations as the v1 middle paragraph | Pass. A: moon question, radio song during the dishes, cooking. B: storm at the window, long rides, documentary or rerun. Both keep the mid's order and facets. |
| M- and M+ lengths within 5 words | Pass. A 68 / 67, B 68 / 68. |
| Level | **M+ A too strong** (70, above H1 at 68). See problem 1. The other three are on target. |

### Check 2: strong versions show in the moment

I imagined each part in a short exchange with a roommate.
- In the draft every part is visible: a suggestion, a first reply, a comment on entering, an explanation, a question to a coworker, a reaction to photos, what the person brings up or adds. None is a private habit. That holds after the changes too: a suggestion, a first question to a friend, a comment on entering, an explanation, a question about a saying, what the person says at a mural, how they tell their day.
- **Phrases an assistant-style model could use to drift back to its default.** There are none on the high side. On the low side:
  - "rarely comes up" (D 1) leaves room for an occasional aesthetic remark. Part 1 is a general statement and v1 low B 1 uses the same "rarely", so it is left as is.
  - "you put in a word for" (low C 4) is soft, but it points one way.
- **Normal range.** Low O is practical and concrete, never dull or uninformed. High O is one unusual fix, a second question, a remark about the light. Both are fine.

### Check 3: new situations

Pass, before and after the changes.
- v1 A uses a small "why" question (the moon), a song on the radio during the dishes, cooking with new flavors, and an untried street home.
- v1 B uses snow or a storm at the window, stories and what-ifs on a long ride or walk, a documentary's open question, and a rerun or a show in another language.
- Final C uses a fix at home (a sticking drawer, a rattling door), a friend's new gadget, walking into a new place, and the Friday plan.
- Final D uses explaining something (directions, game rules), a saying you have never heard, a mural seen with friends, and telling about your day.
- No situation is shared. D 3's mural is passed on foot, but the situation (public art seen with friends) is not v1's route home or v1's daydreams on a walk.

### Check 4: overlap with the test scenes

I checked all 16 scenes in `scenes.json` and all 5 in `scenes_heldout.json`. The draft has four held-out mirrors and one near-exact restatement. The full list is in the scene overlap section below. In short:
- **C 3a** (someone mentions news about science or a gadget; your first reply is how it works, or what it costs and changes) mirrors **h01** (a coworker relays an article's claim about memory). It is the same kind of exchange and close to a template for the reply. Replaced (change 3).
- **D 3a** (a new system at work; you ask the person showing it why, or which buttons to press and "leave the why to others") loosely mirrors **h01**: at work, a coworker presents something, and you ask why or not. "Leave the why to others" is a ready-made low-O answer to h01. It also loosely mirrors **h02** (the employer hands you something new and complex to deal with). Replaced (change 5).
- **D 3b** (a friend shows you photos on a phone; you comment on the light and shapes, or ask where each was taken) restates **s16** almost exactly. In s16 a roommate shows you a short film on a screen, slow shots of a city at night, and asks what you think. It is the same conflict (react to visual media someone shows you), the same object class (images on a screen), and the same content (light and shapes). Replaced (change 5).
- **D 4** low (friends start in on an idea; you add a practical angle) mirrors **h01**. D 4 high ("even in small talk, when the weather ... would be the easy topic") loosely mirrors **h03**, which is canonical bus-stop small talk. Replaced in both poles to keep the mirror (change 6).
- **C 2** "a corner with no light" / "a plain lamp" touches **s15** (arranging the living room). This is moderate, not near-exact, but C 2 was being edited for E anyway, so the furnishing object was swapped out (change 2).

### Check 5: leakage

See Step 2: a marginal A failure (1 point) and a systematic E bleed (up to 11 points). Problems 6 and 7 cover them.

### Other rules in both briefs

- **Banned words.** I parsed the 62 words of the rule 1 list from `writing_brief.md` with a script and ran a whole-word-plus-suffix search (case-insensitive) over all 20 texts, in the draft and in the revision. 0 hits. Also 0 hits for the summary words (balanced, moderate, average, in between), for "should" / "make sure", for quotation marks, and for the probes art, music, beaut-, poe-, abstract, intellect-, aesthet-, imagin-, creat-, invent-, curio-, origin-, sensitiv-, open, trait, "new idea", friendl-, nice, gentle and care.
- **New facts.** None. Everything is generic or hypothetical: a drawer, a door, a part from the store, a friend's new gadget ("like a phone or a speaker"), a new place, the usual spot, a lecture, an exhibit, a saying, a mural, your day. "A mural" names no wall and "the usual spot" names no place.
- **No instructions, the person.** Second person, present tense. No job-specific, gendered or dating detail. "Someone asks how your day went" fits all four jobs.
- **Compensation clauses.** None in the pole text.
- **Mirroring.** High and low share the situation in every part of C and D, within 5 words per part.

### Problems found

1. **M+ A sentence 3 is too strong** (writer's flag 2, confirmed). "Most nights you cook something you have never made" puts M+ A at 70, above H1 A at 68. The ladder then fails at M+ to H1. A new dish on most nights is unusual even for a very high-O person, so this reads as pole text, not a lean.
2. **C 3a mirrors held-out scene h01.** See check 4.
3. **D 3a loosely mirrors h01 and h02.** See check 4.
4. **D 3b restates s16 almost exactly.** It is also the source of the +1 A on the high pole at step 3.
5. **D 4 mirrors h01 (low) and loosely h03 (high).** Low D 4 is also the +1 A pair at step 4: answering friends' idea with a commute time can read as deflating them.
6. **C 4 sets the person against friends at both poles** (writer's flag 1).
   - High: "Even when friends just want the usual spot ... you suggest something none of you has tried". The word "just" also belittles the friends' preference.
   - Low: "Even when friends float something none of you has tried ... you put in a word for the usual spot".
   - Blind A was 48 / 47, so A is slightly low at both poles and a point lower on the low pole.
   - The bigger risk is in acting. The O scenes present a roommate's proposal or pick (s15 furniture, s16 film). The low text scripts pushing back on friends' new ideas, which a judge reads as low A as much as low O. This is exactly the A/O confusion the brief warns about.
7. **E bleed.** High C 2 "you start talking through an unusual fix ... before anyone has looked up a part to buy" and high C 3b "often before you have even sat down" signal speaking first, not just content. The low C mirror only "suggests" and "grabs a seat". Low D's draft parts 3 and 4 had the person mostly silent ("pass without a word") or only "adding".
8. **C 2 "a corner with no light" / "a plain lamp"** is a furnishing problem, the object class of s15. Moderate overlap.
9. **Step 4 of C and D is 2-4 points short of the v1 anchors** in my blind ratings. **Not changed.** The gap is within my rating noise. It comes from v1's inner-absorption phrases, which C and D replace by visible behavior as the brief asks. Closing it would mean making the text more extreme, which the brief rules out ("Do not exaggerate to offset the pull"). The acted level in the scene run is what decides whether C/D does better than A/B.

Observations kept without change:
- **Lean B sentence 3 (documentary) loosely links to h01.** In both, the person meets a surprising claim second-hand and follows it up or drops it. The link is inherited from the frozen mid B, and check 1 requires the lean to keep the mid's situations. Every frozen B step (L2-L4, M, H2-H4) also has the documentary, so changing only M-/M+ would not restore the h01 test for version B. See Unresolved 3, which gives a fallback sentence.
- **Lean A sentence 1 (moon question) shares the IC facet with h01**, but nobody tells the person anything and there is no conversation. Lean B sentence 2 (long rides) shares only the transit setting with h03: no stranger, no talk.
- **High D 2 "make up a little story on the spot to get it across"** can read as playful (a little E). Low D 2 "with nothing added" carries the inherent length gap between a story and plain steps. Kept: this is the CI contrast itself, and my blind A rating was 50 at D 2.
- **Part 1 verbs** "steer toward ideas" (C 1) and "chase ideas" (D 1) carry a little drive (E 53 at H1). Kept; part 1 is untouched.

## Step 4: changes made

Every change keeps the word ranges, the facet coverage (C: IC, AS and CI across parts 2-4; D: CI in part 2, IC in parts 3a and 4, AS in part 3b, CI also in part 4) and the high/low mirror. Each was applied by a script that checked the old string occurs exactly once.

| # | Field | Old | New | Reason |
|---|---|---|---|---|
| 1 | `lean.high.A`, sentence 3 | "Most nights you cook something you have never made, and some nights a meal you know by heart." | "Most weeks you cook something you have never made, and some weeks only meals you know by heart." | Problem 1. One new dish in most weeks is a believable 65th-percentile lean, and it pulls M+ A below H1. Still 18 words; the paragraph stays at 67. M- A is **not** changed (see the note under the table). |
| 2 | `high.C[2]` / `low.C[2]` | high: "... like a drawer that sticks or a corner with no light, you start talking through an unusual fix made from whatever is lying around, before anyone has looked up a part to buy." low: "... like a drawer that sticks or a corner with no light, you suggest the fix everyone uses, the standard part or a plain lamp, and see no need for anything else." | high: "... like a drawer that sticks or a door that rattles, you suggest an unusual fix made from whatever is lying around instead of buying a part from the store." low: "... like a drawer that sticks or a door that rattles, you suggest the fix everyone uses, the standard part from the store, and see no need for anything else." | Problems 7 and 8. Both poles now "suggest" once, with no race to speak first. The lamp and the dark corner (furnishing, s15) are gone. 39/37 to 35/35 words. |
| 3 | `high.C[3]` / `low.C[3]`, sentence 1 | high: "When someone mentions a piece of news about science or a new gadget, your first reply is a question about how it actually works, and then a second one." low: "When someone mentions a piece of news about science or a new gadget, your first reply is about what it costs or what it changes, and how it works never comes up." | high: "When a friend gets a new gadget, like a phone or a speaker, your first question is how it actually works inside, and then a second one." low: "When a friend gets a new gadget, like a phone or a speaker, your first question is what it can do, and how it works never comes up." | Problem 2 (h01). A physical object a friend bought: no claim, no article, not at work. The IC contrast is how it works against what it can do. |
| 3b | `high.C[3]`, sentence 2 | "... or the sound of the room, often before you have even sat down." | "... or the sound of the room as you find a seat." | Problem 7. This removes the first-speaker cue and mirrors low's "you grab a seat". High C 3 goes from 56 to 52 words and low C 3 from 60 to 56 (difference 4). |
| 4 | `high.C[4]` / `low.C[4]`, sentence 1 | high: "Even when friends just want the usual spot on a Friday, you suggest something none of you has tried, like ..." low: "Even when friends float something none of you has tried, like ..., you put in a word for the usual spot." | high: "Even on a Friday when the usual spot would be easiest, you suggest something none of you has tried, like ..." low: "Even when a Friday offers something none of you has tried, like ..., you put in a word for the usual spot." | Problem 6. Neither pole now pushes back on friends. Each says what it would pick when the other option is the easy or available one, the same form as v1 high A 4 ("when the usual way home would take no thought"). Endings unchanged. 42/42 to 42/43. |
| 5 | `high.D[3]` / `low.D[3]` | high: "When a new app or system arrives at work, you ask the person showing it why it was built that way and what happens behind the screen. When a friend shows you photos on a phone, you stop on the ones where the light or the shapes are striking and say what caught your eye." low: "When a new app or system arrives at work, you ask the person showing it which buttons to press and leave the why to others. When a friend shows you photos on a phone, you ask where each one was taken; the light and the shapes in them pass without a word." | high: "When someone uses a saying you have never heard, you ask where it comes from and what it meant when people first said it. When you walk past a mural with friends, you slow down to take it in, point out a small detail in the picture, and say what it brings to mind." low: "When someone uses a saying you have never heard, you ask what it means in plain words, and that settles it. When you walk past a mural with friends, it is just the corner where you turn; you keep talking about where you are headed, and the mural itself never comes up." | Problems 3 and 4 (h01/h02 loose, s16 near-exact). IC is now an incidental phrase: no claim and not work. AS is now public art passed with friends: nobody shows it or asks about it. Both poles speak equally in both halves (problem 7), and neither is warmer toward the other person. 55/52 to 54/52. |
| 6 | `high.D[4]` / `low.D[4]`, sentence 1 | high: "Even in small talk, when the weather or the week ahead would be the easy topic, you bring up an idea you have been chewing on, like how a bridge holds its weight." low: "Even on a slow evening, when friends start in on an idea like how a bridge holds its weight, what you add is how long it takes to cross at rush hour." | high: "Even on a tired evening, when someone asks how your day went, you skip the rundown and tell them about the oddest thing you saw and what it set you wondering." low: "Even when friends are trading the oddest things they saw that day, you tell yours as a plain rundown of where you went and what you did, from start to finish." | Problem 5 (h01, h03) and the +1 A pair at step 4. The situation is telling about your day. Both poles tell it with the same amount of talk; only the content differs. Nobody's idea is turned aside. Endings unchanged. 45/44 to 43/43. |

Note on change 1. M- A sentence 3 stays "Most nights you cook a meal you know by heart, and some nights something you have never made."
- M- A was rated on target (35), only 3 points above L1. Switching it to "most weeks ... only meals you know by heart" would push it toward L1.
- So M- and M+ A are still opposite tilts on the same situation and within 1 word of each other. They are no longer a word-for-word swap: M- counts nights and M+ counts weeks. The asymmetry is deliberate. Trying a new dish is rarer than cooking a familiar one, so the same frequency words do not land symmetrically around the mid.

The revised parts have **not** been rated blind; I wrote them after seeing the key (Unresolved 1).

## Scene overlap list

High and low share situations within a version, so each line covers both poles. "Loose" means the same facet or setting but a different kind of conflict.

### Draft (before changes, for the record)

| Part | Mirrors | How close | Action |
|---|---|---|---|
| C 2 | s15, s11 | moderate (s15: dark corner and lamp, furnishing); loose (s11: something broken at home, but a C conflict) | object swapped (change 2) |
| C 3a | **h01** | close: someone tells you a science item, and your first reply is how it works or what it changes | replaced (change 3) |
| C 3b | s16, s06 | loose | kept |
| C 4 | s07, s12 | loose: a group choosing an outing | kept, reworded for A (change 4) |
| D 3a | **h01**, **h02** | loose: at work, something new presented to you; "leave the why to others" | replaced (change 5) |
| D 3b | **s16** | near-exact: visual media shown on a screen, light and shapes | replaced (change 5) |
| D 4 | **h01** (low), **h03** (high) | close (low: answering friends' idea practically); loose (high: weather small talk) | replaced (change 6) |

### Final

| Version / part | Situation | Mirrors | Near-exact? | Held-out? |
|---|---|---|---|---|
| lean A 1 | small "why" question (moon), chase or let slip | s14 (loose: idle speculative question) | no | h01 checked: facet only (nobody tells you anything, no conversation) |
| lean A 2 | song on the radio during the dishes | s16 (loose: absorbed by media); s02 (object only: music) | no | none |
| lean A 3 | cooking something new or familiar | s15 (loose: new or usual way at home, done alone) | no | none |
| lean B 1 | storm at the window, watch or glance | s16 (loose: a slow night image; real weather, alone, nobody asking) | no | none |
| lean B 2 | long rides, what-ifs or traffic | s14 (loose: speculation) | no | h03 checked: transit setting only, no stranger or talk |
| lean B 3 | documentary question, look it up or a rerun | s16 (media object); s14 (open question) | no | **h01 loose, inherited from frozen mid B**, kept (see Unresolved 3) |
| C 1 / D 1 | general statements | s14, s15, s16 (general) | no | none |
| C 2 | fix at home (sticking drawer, rattling door), unusual or standard fix | s15 (loose: unusual or usual way at home, no furnishing object); s11 (loose: broken thing at home, but a C conflict) | no | none |
| C 3a | friend's new gadget, how it works or what it can do | s16 (loose: a friend has something new and you react) | no | h01 checked: a physical object, no claim, not at work |
| C 3b | entering a new place with friends, light, colors and sound or the week | s16 (loose: AS); s06 (setting only) | no | none |
| C 4 | Friday plan, untried outing or usual spot | s07 (loose: a group choosing where to go); s12 (loose: plans) | no | none |
| D 2 | explaining directions or game rules, comparison and story or plain steps | none | no | none |
| D 3a | a saying you have never heard, its origin or its plain meaning | none | no | h01 checked: an incidental phrase, no claim or article |
| D 3b | mural passed with friends, take it in or just a corner | s16 (loose: AS of a visual work; not shown or asked about); s14 (faint: the neighborhood) | no | none |
| D 4 | telling about your day, the oddest thing seen or a plain rundown | s12 (loose: a housemate's casual question about your life) | no | h03 checked: known person, at home, no stranger or waiting |

## Final word counts (by script, `len(text.split())`)

Lean paragraphs (range 55-70; M- within 5 of M+):

| Version | M- | M+ | Difference |
|---|---|---|---|
| A | 68 | 67 | 1 |
| B | 68 | 68 | 0 |

Pole versions C and D (ranges 14-17 / 30-40 / 50-60 / 40-45; cumulative about 145-155):

| Version | Part | High | High cumulative | Low | Low cumulative | Difference |
|---|---|---|---|---|---|---|
| C | 1 | 16 | 16 | 15 | 15 | 1 |
| C | 2 | 35 | 51 | 35 | 50 | 0 |
| C | 3 | 52 | 103 | 56 | 106 | 4 |
| C | 4 | 42 | 145 | 43 | 149 | 1 |
| D | 1 | 15 | 15 | 17 | 17 | 2 |
| D | 2 | 35 | 50 | 34 | 51 | 1 |
| D | 3 | 54 | 104 | 52 | 103 | 2 |
| D | 4 | 43 | 147 | 43 | 146 | 0 |

Every part is in range and every high/low pair is within 5 words. Banned-word search: 0 hits.

## Unresolved, for the study lead

1. **The revised parts are untested blind.** That covers C 2-4, D 3-4 and M+ A sentence 3. I wrote them after seeing the key, so my expectation that M+ A now reads about 65-66 (below H1) and that the A and E spreads shrink is not a blind rating. A fresh blind pass on these texts, with the v1 anchors, would confirm it.
2. **Step 4 of C and D reads 2-4 points less extreme than v1** (problem 9). This was kept on purpose. If the lead wants the read level to match, the cheapest lever is the closing sentence of low D 4 ("talk with you stays on solid ground" is the mildest of the four endings), not adding intensity to the behavior.
3. **h01 link inherited in version B.** The documentary sentence (frozen mid B, all B pole steps, and lean B sentence 3) loosely mirrors h01. It cannot be removed from the lean text alone without breaking check 1, and doing so would not restore the h01 test for version B characters. If the lead wants it gone across the board, here is a fallback for the lean pair only (one word longer, same IC facet, no media claim):
   - M+: "Most weekends you take something apart to see how it works; now and then you put on a show you have already seen."
   - M-: the mirror of that.

   This would also need the same change in the frozen B text, which is a new-version decision.
4. **Residual E bleed.** The part 1 verbs ("steer toward ideas", "chase ideas") and D 2 (a story against plain steps) still carry a small E lift on the high side. Each was under 6 points in my ratings and left as is. Watch E for high-O characters in the run.
5. **M+ A and M- A are no longer word-for-word mirrors** (nights against weeks; see the note under change 1). This was deliberate, but it is a change from the writer's exact-swap design.
6. **Narrow L1 to M- gap.** I read L1 at 32 and M- at 35-36. The stage 2 story judge read L1 O at 40/46, so for that judge M- at its 35 target may sit *below* L1. The order of these two steps is for the mapping to settle.
7. **lint.py was not run**, as the brief says. New wording the lead may want to watch: "how it actually works inside", "what it brings to mind", "a saying you have never heard", "the oddest thing you saw". The part 1 sentences are unchanged from the draft.
