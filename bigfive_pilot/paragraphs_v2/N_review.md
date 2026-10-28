# Negative Emotionality (N): stage 3 checker review

Inputs:
- the rules: `writing_brief.md`, `writing_brief_v2.md`, `checker_brief_v2.md`;
- the text: `paragraphs_v2_draft/N.json` and `N_notes.md` (left unchanged, same md5 before and after), and `paragraphs_v1/N.json` and `N_review.md`;
- the scenes: `scenes.json`, `scenes_heldout.json`, and the scene section of `DESIGN.md`.

Blind files are in `<scratch>/blind_v2/`. I read only the two writing briefs and `N_blind.json`, then wrote `N_ratings.json` before opening `N_key.json` or anything else. I did not open questionnaire items, `data/` or `results/`, and I did not run `lint.py`.

## Step 1 and 2: blind test (rated on the draft)

### Lean ladder (own domain N)

| Version | L1 | M- | M | M+ | H1 | Rises at every step | M- in 35 ± 10 | M+ in 65 ± 10 |
|---|---|---|---|---|---|---|---|---|
| A | 20 (T736) | **32** (T237) | 50 (T409) | **69** (T368) | 75 (T559) | pass | pass | pass |
| B | 20 (T609) | **33** (T720) | 50 (T404) | **70** (T156) | 76 (T433) | pass | pass | pass |

### Strong ladders (low pole, new versions)

| Version | Step 1 | Step 2 | Step 3 | Step 4 | Moves away from 50 at every step | Step 4 vs v1 L4 anchors (A: 7, T448; B: 6, T329) |
|---|---|---|---|---|---|---|
| C | 23 (T704) | 16 (T507) | 11 (T567) | 9 (T533) | pass | **fail, by a small margin**: 41 from 50, against 43 and 44 |
| D | 21 (T543) | 18 (T700) | 12 (T132) | 9 (T462) | pass | **fail, by a small margin**: same numbers |

When I rated, I gave the step 4 texts less credit than the anchors because of their closing lines. "You sound like yourself again within minutes" and "trouble shows on your face for a minute" both say that a reaction shows. The anchors close with "one small thing rarely touches the rest of your day" and "a bad day leaves you much the same as a good one". See problem 5.

### Leakage (other domains more than 15 from 50)

None. No A rating is below 50, so there is no low-A failure. The largest deviations:

| Code (step) | O | C | E | A | Cue |
|---|---|---|---|---|---|
| T533 (C4) | 50 | 50 | 56 | 58 | offer another night, ask about their week, say thanks; laughing at the bus |
| T567 (C3) | 50 | 50 | 56 | 57 | ask about their week; laughing, chatting at the stop |
| T132 (D3) | 50 | 50 | 53 | 56 | figuring the late friend's phone died and ordering for both of you (trust, consideration) |
| T507 (C2) | 50 | 50 | 53 | 55 | offering another night |
| T462 (D4) | 50 | 50 | 53 | 55 | tone stays easy while friends snap |
| T329 (L4 B, anchor) | 50 | 55 | 50 | 50 | stove and lock "out of habit" |

A rises with the step in C (55, 57, 58). That matches the writer's flagged risk 2: the courtesies lift judged A a little. It stays well under 15, and it moves A up, not down.

## Step 3: adversarial review

### Check 1: lean paragraphs lean, and only lean

- **Tilt from frequency words.** Clear. Each sentence puts the leaning reaction in a high-frequency slot ("most weeks" / "more often than not", "usually" / "mostly", "most days") and the other reaction in a low-frequency slot ("now and then", "once in a while", "on the odd day").
- **Both sides happen.** Yes, in every sentence.
- **No pole devices.** There is no "even when" and no "people who know you" in any lean paragraph (grep).
- **No clause excuses the lean.** None.
- **Same situations as the v1 mid, lengths within 5 words.**
  - Version B keeps all three mid B situations: the stove, friends' good news online, and the stalled checkout line.
  - Version A kept all three mid A situations in the draft. **After my change it keeps two of three.** The Anxiety sentence had to leave the short message from work, because that message mirrors held-out h05 (problem 4).
  - Lengths: M+ minus M- is 0 words for A and 2 words for B.
- **Salience, kept.** In B the low-N side of the stove sentence is an absence ("never crosses your mind") and the high-N side is a vivid act. This pushes M- B up slightly, as the v1 review saw for mid B. My blind rating is 33, inside the band. No change.

### Check 2: strong versions show in the moment

I imagined each part in a short scene with a roommate.
- **Draft.** Every C and D part shows what the person says or does with or in front of someone. No part is only a private habit.
- **Drift phrases** that a helpful-assistant model could use:
  1. **The closing lines** "within minutes" and "for a minute" (the writer's flagged risk 3). They give the actor permission to show a visible negative reaction first in every scene ("Ugh, that's annoying ... okay"). The judges read that as moderate N, which is the stage 2 gap: low N was acted near 20 although it read at 7. The blind test agrees, with step 4 short of the anchors. **They weaken step 4, so I changed them** (problem 5).
  2. **"say plainly that it is a letdown"** (D2) and the new **"it has been a long few weeks"** (C2). Each admits a feeling out loud. That is the brief's own recipe for low N ("say so plainly, move on"). It keeps the person ordinary now that part 4 no longer concedes a reaction. Kept.
  3. **"say thanks"** (C4). This is a gracious-assistant phrase, but it pulls toward higher A, not higher N. It also carries the N signal: someone who is rattled or defensive does not thank the person who caught the mistake. Kept (see check 5).
- **Normal range.** Every reaction is something an ordinary employed adult does: pressing the elevator call button, writing off a small loss, asking about other dates. The person registers the bad news, so nothing reads as indifference or as superhuman.

### Check 3: new situations

| | Situations |
|---|---|
| v1 A and B | a message from work asking to talk; a rainy day off; Wi-Fi or a drawer; replaying something said; the stove and lock; friends' good news online; the checkout line or a late delivery; a free day before a hard week |
| C (final) | a gray stretch at work, when a friend asks how you are; an elevator that stops between floors; a vending machine that eats your money; a mistake caught in front of a full room |
| D (final) | time off turned down at work; a late friend who stops answering; a grocery bag that splits and a jar that breaks; a day out that goes wrong at every turn |

None is shared. Two pairs are close in kind but are different situations:
- C2's dull stretch at work has already happened, and the reply turns forward. v1 B4 is dread about the week ahead.
- C2 and D2 are both at work, but one is a mood after dull weeks and the other is a request turned down.

### Check 4: overlap with the test scenes

The full list is below. In short:
- C2 restated s05 almost exactly.
- The draft mirrored three held-out scenes: C3 the bus at the stop (h03), C3 waiting to hear back (h05), and lean A's message from work (h05).
- D3 shared h04's distinctive object, a dead phone.

All five were changed (problems 1 to 4 and 6).

### Check 5: leakage

None over 15, and no low A. The A lift on the low pole (writer's risk 2) is real but small: +5 to +8 in C, and up to +6 in D. Two of the three warm cues in C go out with the situations replaced for other reasons: "offer another night" (C2) and "ask about their week" (C3). "Say thanks" stays for the reason in check 2. I expect C to lose most of its A lift, but this is untested.

### Other rules in both briefs

- **Banned words.** I parsed the 62 words of the rule 1 list from `writing_brief.md` with a script. A case-insensitive prefix grep (`\bword`) over all ten new paragraphs and parts gave 0 hits.
- **Other greps.**
  - Compensation markers (but, though, although, still, anyway, in the end): one hit, "but" inside "button". That is a false positive.
  - Instructions (should, make sure, must, try to): none.
  - Summary words: none.
  - Quotation marks: none.
  - Near-labels (anxiety, depress-, volatil-, stress, panic, calm-, worr-, nerv-, tense, relax-): none.
  - "Even when" and "people who know" appear only in C4 and D4.
- **New facts.** None. "An elevator", "a vending machine", "a grocery bag", "a full room" and "the time off you asked for" are generic, and so are the people: a friend, a coworker, the person you live with.
- **The person.** Nothing is job-specific ("at work" only), gendered or romantic. Present tense, second person, no lists.

### Problems found

1. **C2 restates s05 almost exactly** (the writer's flagged risk 1). "When a friend cancels an hour before you were meant to meet" has the same people, the same conflict and even the same timing as s05, "A friend cancels your plans an hour before you were supposed to meet." It would script the s05 reply for every C persona at steps 2 to 4. **Replaced.**
2. **C3, sentence 2 mirrors held-out h03.** "When the bus pulls away just as the two of you reach the stop, you laugh, check when the next one comes, and pick up where you left off" shares the bus, the stop, a bus-timing setback and talking while you wait at the stop. h03 is "your bus is running twenty minutes late, and the person waiting next to you at the stop starts making conversation." **Replaced.**
3. **C3, sentence 1 loosely mirrors held-out h05.** "When a friend asks whether you have heard back about something that matters, you say not yet, that you will know soon enough ..." describes waiting on an important result you cannot get yet. That is the core of h05: a voicemail about a blood test, no reason given, the office closed until morning. **Replaced.**
4. **Lean A, sentence 1 mirrors held-out h05.** "A short message from work asking to talk" is an unexplained request to get in touch, followed by an evening of not knowing ("turning it over all evening" / "out of your head by dinner"). h05 has the same structure. `DESIGN.md` itself names "an unclear message" as a kind of situation the held-out scenes share with the v1 text.
   - The checker brief says any held-out mirroring must be removed. So I replaced this one sentence in both M- and M+ with an Anxiety situation from v1 version A itself: part 4, not knowing how something you said came across. Version A thus keeps its own set of situations.
   - **This conflicts with check 1** (lean A should use mid A's situations). It is the one judgement call in this review; see Unresolved 1 for the revert text.
5. **Step 4 of C and D is short of the v1 anchors** (blind 9 against 7 and 6), and the closing lines license a visible reaction (check 2). The writer added the concession so that the person is not superhuman. Part 2 already does that job ("it is a letdown", and now "a long few weeks"). **Both closing lines changed** so that they no longer grant a reaction window. The facet coverage, the "people who know you" ending and the word counts are kept.
6. **D3: "you figure their phone died"** uses h04's distinctive detail ("their phone is dead"). The situation itself is not h04: a late friend is not a stranger asking to borrow your phone. Since the held-out rule is strict and the fix is three words, **changed**.

Checked and kept:
- **Lean B, stalled checkout line, against h03.** They share only a backdrop: waiting out a delay in public. h03's conflict is a stranger starting a conversation, and the objects differ (a store line, not a bus or a stop). It is also a frozen mid B situation that check 1 requires. Kept, and listed.
- **C4 against s13.** A mistake of yours caught by someone else in front of a room is not s13: there you find your own error late at night, in a report already sent. Same broad kind (a work mistake), different objects and conflict. s13 is not held out. Kept.
- **D3a (the late friend) against s05.** Both involve a meetup with a friend going wrong, but here the friend is late and silent, while in s05 the friend cancels. The conflict is different (uncertainty, not a letdown), and s05 is not held out. Kept.
- **M+ close to H1.** In the blind test M+ is 69 to 70 and H1 is 75 to 76. H1 is one abstract sentence and was acted at only 35/60 in stage 2, so the concrete M+ may be acted above H1. Both are honest descriptions; the mapping decides. No change.

## Step 4: changes made

All changes are in `paragraphs_v2/N.json`. Nothing else differs from the draft.

| # | Where | Old | New | Reason |
|---|---|---|---|---|
| 1 | low C2 (whole part) | When a friend cancels an hour before you were meant to meet, you text back that it is a shame and offer another night, and by the time you put the phone down you are already planning the evening. | When a friend asks how you are doing after a dull, gray stretch at work, you say it has been a long few weeks, and in the same breath you mention something you are looking forward to. | Problem 1 (near-exact s05). Keeps the Depression facet: a low stretch does not sink the mood, and the reply turns forward at once. It is still said out loud to someone. It also drops "offer another night" (A lift). 39 to 37 words. |
| 2 | low C3, sentence 1 | When a friend asks whether you have heard back about something that matters, you say not yet, that you will know soon enough, and ask about their week. | When an elevator stops between floors with you and a friend inside, you press the call button, say it will get moving soon, and go back to what you were saying. | Problem 3 (h05). Keeps Anxiety as fear in the moment, with a friend present. It also drops "ask about their week" (A lift). |
| 3 | low C3, sentence 2 | When the bus pulls away just as the two of you reach the stop, you laugh, check when the next one comes, and pick up where you left off. | When a vending machine at work eats your money while a coworker looks on, you laugh, write it off, and walk back talking about something else. | Problem 2 (h03). Keeps Emotional Volatility: a small, irritating loss in front of someone gets no flare-up. Part 3 goes from 57 to 57 words. |
| 4 | low C4, closing sentence | People who know you say that when plans go sideways, you sound like yourself again within minutes. | People who know you say that when plans go sideways, you sound like yourself the whole time. | Problem 5 and the writer's risk 3: no visible reaction window. Same length (17). |
| 5 | low D3, sentence 1 | ... you figure their phone died and order for both of you. | ... you figure they are on their way and order for both of you. | Problem 6 (h04's dead phone). Same benign reading, same act. Part 3 goes from 55 to 57. |
| 6 | low D4, closing sentence | People who know you say trouble shows on your face for a minute, then it is gone. | People who know you say a run of bad luck leaves you just as it found you. | Problem 5 and the writer's risk 3. "Bad luck" ties back to D1. Same length (17). |
| 7 | lean low A, sentence 1 (M-) | Most weeks a short message from work asking to talk is out of your head by dinner, and now and then one keeps you turning it over all evening. | When you are unsure how something you said came across, more often than not it is out of your head by dinner, and now and then you replay it all evening. | Problem 4 (h05). The situation comes from v1 A part 4. The tilt (frequent low side) and the Anxiety facet are unchanged. 29 to 31 words. |
| 8 | lean high A, sentence 1 (M+) | Most weeks a short message from work asking to talk keeps you turning it over all evening, and now and then one is out of your head by dinner. | When you are unsure how something you said came across, more often than not you replay it all evening, and now and then it is out of your head by dinner. | Mirror of change 7. |

Facet coverage after the changes:
- **C:** Depression (C2), Anxiety (C3 sentence 1, C4), Emotional Volatility (C3 sentence 2).
- **D:** unchanged. Depression (D2), Anxiety (D3 sentence 1), Volatility (D3 sentence 2, D4).
- **Lean:** all three facets in each paragraph, one per sentence.

## Scene overlap list (final text; draft mirrors noted)

All 16 scenes in `scenes.json` and the 5 in `scenes_heldout.json` were checked against every part and paragraph.

| Text | Situation | Mirrors | Near-exact? | Held-out? | Action |
|---|---|---|---|---|---|
| lean A, s1 (draft) | message from work asking to talk | **h05** (unexplained request to get in touch, evening of not knowing); s13 loose | no | **yes** | replaced (changes 7, 8) |
| lean A, s1 (final) | unsure how something you said came across | s08 loose (afterward, how your words landed) | no | none | kept |
| lean A, s2 | rainy day off | s05 loose (free time spoiled; nobody cancels) | no | none | kept (frozen mid) |
| lean A, s3 | sticking drawer | s02 loose (annoyance at home; in s02 the source is a roommate) | no | none | kept (frozen mid) |
| lean B, s1 | turning back to check the stove | none | | none | kept |
| lean B, s2 | friends' good news online | none | | none | kept |
| lean B, s3 | stalled checkout line | h03 backdrop only (waiting out a delay in public); not its conflict, and different objects | no | not a mirror of its conflict | kept, flagged |
| C1, D1 | general statement | none | | none | kept |
| C2 (draft) | friend cancels an hour before | **s05** | **yes** | none | replaced (change 1) |
| C2 (final) | friend asks how you are after a gray stretch at work | s12 loose (asked about yourself, forward-looking answer; s12 asks about weekend plans) | no | none | kept |
| C3 s1 (draft) | asked whether you have heard back about something that matters | **h05** loose (waiting on an important result) | no | **yes** | replaced (change 2) |
| C3 s1 (final) | elevator stops between floors | none | | none | kept |
| C3 s2 (draft) | bus pulls away as you reach the stop | **h03** (bus, stop, timing setback, talking while you wait) | close | **yes** | replaced (change 3) |
| C3 s2 (final) | vending machine eats your money | none | | none | kept |
| C4 | mistake caught in front of a full room | s13 loose (own work mistake; s13 is a private late-night discovery in a sent report) | no | none | kept |
| D2 | time off turned down at work | none (h02 checked: employer paperwork, but its conflict is a choice with a deadline) | | none | kept |
| D3 s1 | friend late and not answering texts | s05 loose (meetup with a friend going wrong; late, not cancelled). Draft wording shared h04's dead phone | no | object only (h04) | wording changed (change 5) |
| D3 s2 | grocery bag splits, jar breaks in the doorway | none | | none | kept |
| D4 | day out goes wrong, friends snapping | none (s07 checked: a group of people, but the conflict there is who chooses) | | none | kept |

No final text mirrors any held-out scene. The new text does not touch s01, s03, s04, s06, s09, s10, s11, s14, s15 or s16.

## Final word counts (by script, `len(text.split())`)

| Paragraph | Words | Per sentence | M+ minus M- | Range 55-70 |
|---|---|---|---|---|
| M- A (`lean.low.A`) | 69 | 31 / 22 / 16 | 0 | ok |
| M+ A (`lean.high.A`) | 69 | 31 / 22 / 16 | | ok |
| M- B (`lean.low.B`) | 67 | 25 / 20 / 22 | 2 | ok |
| M+ B (`lean.high.B`) | 69 | 25 / 22 / 22 | | ok |

| Version | Part 1 | Part 2 | Part 3 | Part 4 | Cumulative |
|---|---|---|---|---|---|
| low C | 17 | 37 | 57 | 43 | 17 / 54 / 111 / 154 |
| low D | 17 | 38 | 57 | 43 | 17 / 55 / 112 / 155 |

Every part is inside its range (14-17, 30-40, 50-60, 40-45), and both cumulative totals are inside 145-155.

## Unresolved, for the study lead

1. **Lean A against mid A (problem 4).** I applied the held-out rule over the same-situations rule.
   - **Cost.** On h05, M- and M+ A no longer carry the template that M A (and v1 L2 to L4 and H2 to H4 A) carry. The version A ladder is therefore not like-for-like on that one scene.
   - **To revert,** restore the draft's first sentence in both paragraphs. M-: "Most weeks a short message from work asking to talk is out of your head by dinner, and now and then one keeps you turning it over all evening." M+: "Most weeks a short message from work asking to talk keeps you turning it over all evening, and now and then one is out of your head by dinner." That brings both paragraphs back to 67 words.
   - **Either way:** the frozen v1 version A text templates the h05 reply for N personas at L2 to L4, M and H2 to H4. The held-out N result for version A should be read with that in mind, or computed on version B only.
2. **Not re-rated blind.** The changed parts have not been rated blind: C2, C3, both closing lines, D3 and the first sentence of lean A. A fresh rater should check two things. First, whether step 4 of C and D now reaches the v1 anchors. Second, whether lean A still lands near 35 and 65; its new Anxiety sentence is about rumination, not anticipation.
3. **A lift on the low pole.** Measured +5 to +8, under the 15 limit, never low. Most warm cues in C are gone with the replaced situations; "say thanks" (C4) and "order for both of you" (D3) remain. If the scene judges show judged A rising with the low-N step, these are the phrases to look at.
4. **M+ against H1 when acted.** H1 is a single abstract sentence, acted at 35/60 in stage 2. The concrete M+ may be acted above it. This is for the mapping, not the text.
5. **lint.py** was not run, as the brief says. Changes 1 to 3 and 6 to 8 are new sentences, so they are the ones to watch in its output.
