# Extraversion (E): stage 3 checker review

Checker for D = E. Facets: Sociability, Assertiveness, Energy Level. E has Task 1 (lean paragraphs M- = `lean.low`, M+ = `lean.high`, versions A and B) and Task 2 for the high pole (`high.C`, `high.D`).

Files:
- input: `paragraphs_v2_draft/E.json`, `paragraphs_v2_draft/E_notes.md` (left unchanged; md5 of `E.json` `1cc5e140...` before and after)
- output: `paragraphs_v2/E.json`
- blind files: `<scratch>/blind_v2/E_blind.json`, `E_ratings.json`, `E_key.json`

## Step 1 and 2: blind test

Before rating I read only the checker brief, the two writing briefs and `E_blind.json`. I rated all 20 texts on O C E A N, wrote `E_ratings.json`, and only then opened the key.

How blind this was:
- The lead's task message (read before rating) said which kinds of text were new for E and named the writer's three risks. The form also gives the step away: one sentence means step 1, "some weeks" means M, "most weeks / now and then" means a lean paragraph, and nested parts show steps 2 to 4. So the **order** of each ladder is an upper bound. The **levels** (M- and M+ against 35 and 65, and step 4 against the v1 anchors) are the informative part.
- The stage 2 tables in `writing_brief_v2.md` were in view and could anchor the ratings.

### Lean ladders (own domain E)

| Version | L1 | M- | M | M+ | H1 | Rises every step | M- in 35 ± 10 | M+ in 65 ± 10 |
|---|---|---|---|---|---|---|---|---|
| A | 20 (T348) | **33** (T522) | 50 (T820) | **68** (T834) | 80 (T521) | yes | yes | yes |
| B | 22 (T359) | **32** (T997) | 50 (T411) | **68** (T514) | 78 (T377) | yes | yes | yes |

Both pass. The gaps are 10-13 (L1 to M-), 17-18 (M- to M), 18 (M to M+) and 10-12 (M+ to H1).

### Strong ladders (high pole)

| Version | H1 | H2 | H3 | H4 | Moves away from 50 every step | H4 vs v1 H4 A (95, T557) | H4 vs v1 H4 B (96, T216) |
|---|---|---|---|---|---|---|---|
| C | 80 (T917) | 86 (T984) | 91 (T252) | **95** (T940) | yes | equal | 1 point short |
| D | 78 (T909) | 86 (T563) | 91 (T432) | **95** (T675) | yes | equal | 1 point short |

Both ladders rise at every step. Step 4 matches the v1 A anchor and is one point under the v1 B anchor. At 95-96 that is inside my rating resolution, so I read it as a borderline pass rather than a real gap. I did not make part 4 more extreme: the brief asks for visibility, not extremity, and says not to exaggerate to offset the pull.

### Leakage (other domains more than 15 from 50)

None. The largest off-domain ratings:

| Text | Step | Rating | Cue |
|---|---|---|---|
| T675 | H4 D | A 57 | introduces everyone, finds what they have in common, asks three questions back |
| T216 | v1 H4 B | A 55 | invites everyone, rounds people up |
| T432 | H3 D | A 53 | sorts out the wrong order for the table |
| T940 | H4 C | A 47 | talks a friend who wanted to rest into going anyway |
| T940, T252 | H4 C, H3 C | C 52 | posts a time and a place |
| T216, T557, T940 | H4 B, H4 A, H4 C | N 48 | laughing, loud about good news |

All are within 7 points of 50. The O-specific and low-N rules do not apply to E. The writer's third risk (high E reading as low A) shows only as A 47 for C4, below the threshold; C4 was replaced anyway, for scene s05 (problem 3).

## Step 3: adversarial review

### Check 1: lean paragraphs lean, and only lean

| Rule | Result |
|---|---|
| Tilt clear from frequency words | Pass. Every sentence puts one side first with "more often than not / usually / most days / most weeks" and the other with "now and then / only sometimes / once in a while". |
| Both sides still happen | Pass. Each sentence names both behaviors. |
| No pole devices | Pass. A grep found no "even", "have learned" or "who know you" in any lean paragraph. |
| No clause excuses the lean | Pass. No but / though / although / anyway / in the end; the minority side is given only as a frequency. |
| Same situations as the v1 middle paragraph | B: pass (lunch with coworkers, group photo, days off). A: the draft passed, but its first situation mirrors held-out scene h03, so I replaced it (problem 1). A now keeps two of the three mid A situations (group decision at work; pace and good news). |
| M- and M+ within 5 words | Pass. A 66 / 66, B 66 / 66. |
| Mirroring | Exact. M- and M+ use the same words and swap the two behaviors. |
| 55 to 70 words | Pass. |

### Check 2: strong versions show in the moment

I pictured each part in a short exchange with a roommate. Every part of C and D is something said or done with other people: answering a text by calling, making a plan concrete in a group chat, saying yes to coffee and talking all the way there, rallying a group for a friend's invitation, talking from the doorway, waving a server over, keeping a car ride talking, introducing friends. None is a private habit. Everyone in it holds a job and has ordinary friends.

Phrases a helpful-assistant model could use to drift back to its default:
- "ask three questions back" (D2): attentive question-asking is an assistant habit. Kept, because it sits inside a stream of the person's own talk ("talking before the door is open", "your week in full detail").
- "sorts it out for the table" (D3): could slide into accommodating service. Kept, because the act is taking charge in front of a stranger.
- "find what they have in common" (D4): a facilitator move. Kept; the part is about pulling people together, and it rated A 57 at most.

No change was needed for this check beyond the replacements below.

### Check 3: new situations

- v1 A uses a stranger in a line, a silent group decision at work, walking and talking fast, good news, and an all-day training. v1 B uses lunch with coworkers, a group photo, a toast, a busy day off, storytelling, and a celebration party.
- **Writer risk 1, D2 (an acquaintance in a hallway) against v1 A2 (a stranger in a line).** Close: both are an unplanned chance for small talk with someone in passing, where you stop and talk at length. It also loosely mirrors h03. Replaced (problem 2).
- **Writer risk 2, C3 (a plan in a group chat that goes in circles) against v1 A3 (speaking first when a group at work goes silent).** The settings differ (friends in a chat against coworkers in a meeting), but the trigger is the same: a group that cannot settle, and you go first. s07 has the same trigger. I changed the trigger only (problem 4).
- C and D share no situation. After the changes, C covers a friend's text, a group chat, a coffee invitation and a friend's group invitation. D covers a friend's door, a group meal, a car ride and a room of friends who have not met. C2 and D2 share a device (a short contact that runs long), but in different situations.
- The brief's MBTI example was also checked. The draft C4 ("after a draining week ... going anyway") reused its part 4 device ("Even on a tiring weeknight, when going to bed would be easier"); the replacement drops it. A first rewrite of C3 ("you are the one who posts a time and a place and asks who is in") came too close to the example's "it is usually you who texts a few people to ask who wants to get breakfast", so the final C3 has the person turn someone else's idea into a plan.

### Check 4: overlap with the test scenes

See the overlap list below. One held-out scene, h03 (a person waiting next to you at a late bus stop starts making conversation), is mirrored by the draft in two places, and both were removed (problems 1 and 2). One non-held-out scene, s05, is restated almost exactly by draft C4 (problem 3).

### Check 5: leakage

None above 15 points (see the Step 2 table).

## Problems found

1. **Lean A, sentence 1, mirrors held-out scene h03.** "chat with the person next to you in a slow line / put in earbuds and read" is the same choice h03 tests: whether to talk with a stranger next to you while you are stuck waiting. Only the objects differ (a line against a bus stop), and the lean tells the character in advance how often to do each. The checker brief says any held-out mirroring must be removed, even a loose one. That collides with check 1 (keep the mid A situations), because the sentence comes from the frozen mid A. I followed the held-out rule, since it is the stricter "must" and the lean paragraph is new text, and changed only that sentence, in both M- and M+.
2. **D2 loosely mirrors h03 and is close to v1 A2** (writer risk 1). Running into someone in a hallway and stopping to talk is the same kind of unplanned small talk in passing.
3. **C4 restates scene s05 almost exactly.** s05 is "A friend cancels your plans an hour before you were supposed to meet". C4 has the same objects (a friend, your plans, calling them off) and the same conflict (the friend wants out), and it answers it in advance (you talk them into going). It is the same pattern the v1 checker replaced in v1 B4 for s06. It also carries writer risk 3 (overriding a tired friend's stated wish to rest, rated A 47) and the brief example's tiring-week device.
4. **C3, first sentence, shares the group-deadlock trigger with v1 A3 and s07** (writer risk 2). The objects differ from s07 (a chat with friends about a weekend against four new acquaintances choosing dinner), so this is not an almost-exact restatement, and "weekend plan" also touched s12 loosely. Removing the trigger cost one clause.
5. **Step 4 strength is borderline** (95 against v1 anchors 95 and 96). Not changed (see Step 2).

Writer risk 3 for D3 (chatting with the driver after the others doze off) was checked and kept. The person keeps the driver company, the others are friends, and H3 D rated A 53, with no low-A reading.

## Step 4: changes made

All other text is word-for-word the draft.

| Where | Old | New | Reason |
|---|---|---|---|
| lean.high.A, sentence 1 | More often than not, you chat with the person next to you in a slow line; now and then you put in earbuds and read. | More often than not, you move from group to group at family gatherings; now and then you stick with one or two people. | Problem 1 (h03). Still Sociability, still a frequency tilt toward the high side, with the same frequency words. A family gathering is not in any scene, in v1, in C/D or in the brief's example. |
| lean.low.A, sentence 1 | More often than not, you put in earbuds and read in a slow line; now and then you chat with the person next to you. | More often than not, you stick with one or two people at family gatherings; now and then you move from group to group. | Problem 1. Exact mirror of the M+ sentence. The low side still talks with people, so the sentence does not describe avoiding company. |
| high.C part 3, first sentence | When a group chat goes in circles over a weekend plan, you post a time and a place and ask who is in. | When friends in a group chat float an idea, you turn it into a time and a place and ask who is in. | Problem 4. Same Assertiveness move (proposing the plan and pulling people in), with no deadlock (v1 A3, s07) and no weekend (s12). Someone else floats the idea, which keeps it apart from the brief example's "you text a few people to ask who wants". The rest of the part is unchanged. |
| high.C part 4 | After a draining week, when a friend offers to call off your plans so you can both rest, you talk them into going anyway and have them laughing ten minutes in. People who know you say you can get anyone off the couch. | When a friend invites a group to something and the replies are all maybes, where one more maybe would be easier, you answer yes and spend the week winning the rest over. People who know you say you can get anyone off the couch. | Problem 3 (s05, the A risk, the example's device). It keeps the part 4 shape (the easier option, then the behavior, then the same reputation line), stays in C's channel of plans and invitations, and covers Sociability and Assertiveness. Nobody cancels and nobody's stated wish is overridden. |
| high.D part 2 | Passing someone you know in a hallway, you say hello first, then stop to tell them about your morning in full detail, ask three questions back, and fifteen minutes later you are both still standing there. | Stopping by a friend's place for a minute, you are talking before the door is open, tell them about your week in full detail, ask three questions back, and an hour later you are both still talking. | Problem 2 (h03, v1 A2). The visit is planned, with a friend, and nobody is waiting, so it is not a chance encounter. Most of the draft wording is kept. Sociability and Energy as before; "you are both still talking" keeps the talk mutual, so it does not read as overstaying. |

The revised parts were not blind re-rated, because I had already seen the key. Each change keeps the frequency words (lean) or the part's structure and strength cues (C, D).

## Scene overlap list

Scenes checked: s01-s16 (`scenes.json`) and h01-h05 (`scenes_heldout.json`). "Loose" means the same kind of situation with different objects; loose mirrors of non-held-out scenes are listed and kept.

| Text | Situation | Scenes mirrored | Action |
|---|---|---|---|
| lean A s1 (draft) | waiting in a slow line next to a stranger: chat or earbuds | **h03** (close: an idle wait next to a stranger, whether to talk) | replaced |
| lean A s1 (v2) | family gatherings: group to group, or one or two people | none | none |
| lean A s2 | group decision at work: speak up first or let others run it | s07 loose (a group choosing; no deadlock in the lean text) | listed (inherited from mid A, also listed in v1) |
| lean A s3 | walking pace; sharing good news | none | none |
| lean B s1 | lunch: join coworkers and get them talking, or eat alone | none. h01 shares the setting (a break at work with a coworker), but its request is to respond to an idea (O), not whether to seek company. | none (closest call left; inherited from mid B) |
| lean B s2 | group photo: round people up or stand where told | none | none |
| lean B s3 | days off: busy or slow at home | s12 loose (free-time plans) | listed |
| C1 | general statement | none | none |
| C2 | a friend's short text, answered with a call | none (h05 is a message asking for a call back, but it is an unexplained medical message, an N conflict) | none |
| C3 s1 (draft) | group chat going in circles over a weekend plan | s07 (same trigger: the group cannot settle; objects differ); s12 loose | trigger changed |
| C3 s1 (v2) | friends float an idea in a group chat; you make it a plan | s07 loose at most (group planning, no indecision) | listed |
| C3 s2 | asked to grab a coffee: yes at once, talk all the way | s03, s06 loose (an invitation and how you answer; different asker, setting and people) | listed |
| C4 (draft) | a tired friend offers to call off plans; you talk them into going | **s05** almost exact (a friend, your plans, calling them off) | replaced |
| C4 (v2) | a friend's group invitation draws maybes; you say yes and win the rest over | s03, s06 loose (an invitation answered yes) | listed |
| D1 | general statement | none | none |
| D2 (draft) | passing an acquaintance in a hallway, long chat | **h03** loose (unplanned small talk in passing) | replaced |
| D2 (v2) | stopping by a friend's place, an hour of talk | none | none |
| D3 s1 | a wrong order at a group meal; you wave the server over | none (s07 also has a group and a meal, but its conflict is choosing where to eat) | none |
| D3 s2 | a long ride with friends; talking after the others doze off | none (transit setting but no stranger and no wait, unlike h03) | none |
| D4 | friends from different circles in one room; you introduce them | s06 loose (unfamiliar people at a social gathering; in s06 you are the newcomer, in D4 you introduce others) | listed |

After the changes, no part mirrors h01-h05.

## Final word counts (script: `len(text.split())`)

Lean (55-70; M- and M+ within 5 words):

| Version | M- | M+ | Difference |
|---|---|---|---|
| A | 66 | 66 | 0 |
| B | 66 | 66 | 0 |

High C and D (parts 14-17, 30-40, 50-60, 40-45; total about 145-155):

| Part | C | C cumulative | D | D cumulative |
|---|---|---|---|---|
| 1 | 16 | 16 | 15 | 15 |
| 2 | 39 | 55 | 37 | 52 |
| 3 | 54 | 109 | 54 | 106 |
| 4 | 44 | 153 | 44 | 150 |

- **Banned words.** A grep for every banned word in `writing_brief.md`, plus balanced, moderate, average and in between, as whole words and as substrings, plus the stems extrover, extraver, introver, assert, energ, enthus, sociab and outgo: 0 hits.
- **Other patterns.** No quotation marks, should, make sure, but, though, although or anyway. "even" does not occur at all. "who know you" occurs only in the part 4 endings of C and D, where the brief requires it.
- **Facets after the changes.**
  - C: Sociability in C2 and C4, Assertiveness in C3 (the group plan) and C4 (winning the rest over), Energy Level in C3 (the coffee).
  - D: Sociability and Energy Level in D2, Assertiveness in D3 (the server), Energy Level in D3 (the ride), Sociability and Assertiveness in D4.
  - Lean A and lean B: one sentence per facet, as before.

## Unresolved

- **Lean A against check 1.** Lean A now keeps two of the three mid A situations. If the lead prefers the strict tilt-of-mid design, revert sentence 1 to the draft and accept the h03 overlap for A-version cells.
- **v1 E version A mirrors h03, whatever is done here.** Mid A and frozen v1 high/low A part 2 ("Stuck in a slow line or a waiting room, you strike up a conversation with the person next to you") restate h03 almost exactly. So h03 is not a clean generalization test for E version A cells at M and at steps 2-4 in either direction. I suggest splitting the held-out E result by version, or at least reporting it.
- **Lean B lunch against h01.** I judged it not a mirror, since only the setting is shared. The lead may read it more strictly.
- **Not re-rated blind.** The changed parts (lean A sentence 1, C3 sentence 1, C4, D2) were not blind re-rated. Step 4 was borderline before the change (95 against 96), and the new C4 swaps the tired-week contrast for a group rally, so the step 4 level should be checked in the run.
