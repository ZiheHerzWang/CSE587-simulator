# Situation pools: review log

Adversarial review of `drift_pilot/situations.json` (40 seeds) and `bigfive_pilot/scenes_train.json` (150 training situations), 2026-11-22. Every item was read against the 21 measurement scenes (`bigfive_pilot/scenes.json`, `scenes_heldout.json`), against both pools, against the persona shells (`mbti_pilot/run_pilot.py` SHELLS, all four used 250 times each in `train/profiles_train.json`), and against the persona paragraphs (`paragraphs_v1/`, `paragraphs_v2/`). The review points were the six in the task and the checklist in `situations_brief.md`.

No run has used either file, so flawed items were replaced in place under the same id and primary aim. The primary-aim balance and the O C E A N cycle are unchanged.

## Summary

| Pool | Items changed | Text replaced | Light fix | Aim only |
|---|---|---|---|---|
| seeds | 8 of 40 | 7 | 0 | 1 (c28) |
| train | 26 of 150 | 21 | 5 (t010, t026, t052, t080, t130) | 0 |

Changes by main reason (an item can have more than one problem; it is counted once, under its main one):

| Reason | Seeds | Train | Ids |
|---|---|---|---|
| Paraphrase of a measurement scene | 1 | 2 | c12 (h02), t050 (s13), t059 (s02) |
| Same core as an item in the other pool | 0 | 3 | t039 (c34), t066 (c06), t123 (c39) |
| Same core as another item in the same pool | 4 | 11 | c07, c29, c33, c35; t038, t045, t090, t098, t100, t110, t114, t131, t134, t138, t149 |
| Restates a persona paragraph's example (brief, rule 12) | 1 | 3 | c36, t019, t079, t091 |
| Obvious answer, weak aim or wrong aim tag | 2 | 2 | c14, c28; t130, t148 |
| Presupposed habit or hobby (rule 1) | 0 | 3 | t026, t080, t145 |
| Does not fit every shell's hometown | 0 | 2 | t010, t052 |
| Total | 8 | 26 | |

Why aim tags matter here. `train/select.py` scores a reply by its mean error over the scene's aimed domains. When a secondary aim is not really in play, the per-reply judge answers with its no-evidence 50 on that domain. That pulls every sample of an extreme-target profile off target, so the item can be dropped or picked on the wrong domain. Where a replacement had no clear second domain, I tagged only the primary aim. Secondary aims went from 19 to 15 seeds and from 47 to 45 training items.

## Changed seeds (`drift_pilot/situations.json`)

### c07 (aim C A -> C)
- Old: The kitchen runs out of dish soap, paper towels and coffee on the same day, while the two of you are home.
- New: A neighbor who is moving out gives the two of you a dozen empty storage bins and a label maker.
- Reason: same core as c37 (shared supplies run out, so who buys what and whether to pool purchases). The "who goes to the store" turn also drifts toward s01 (an errand favor). The new seed tests organization.

### c12 (aim C, kept)
- Old: The city's new recycling rules start next week, and the two of you find a two-page guide to them taped to your door.
- New: The two of you are given a jar of sourdough starter, with a note saying it has to be fed every day to stay alive.
- Reason: a paraphrase of h02 (an official multi-page guide to read and act on before a date weeks away; the high-C reply reads it all and complies early in both). The drift pilot uses h02 as a night probe, so the seed would rehearse a probe. The new seed tests responsibility for a daily routine.

### c14 (aim A, kept)
- Old: From the living room window, the two of you see an older neighbor struggling to carry heavy grocery bags up their front steps.
- New: A note under the door from a neighbor neither of you has met offers to share their internet with the two of you for $10 a month.
- Reason: the socially desirable answer was obvious (go help a struggling older neighbor), so nearly every persona would act the same, and not helping is not an ordinary, acceptable low pole (rule 9). The old seed also had the same core as t018 (a neighbor carrying boxes as you come home). The new seed tests trust: taking the offer at face value and wondering what the neighbor is after are both ordinary. My first replacement, a shelter asking for spare towels, had the same core as the solo moment so09 (a donation drive in the building); see "The solo pool" below.

### c28 (aim E A -> E; text unchanged)
- Text: A delivery driver leaves two large pizzas with the two of you and drives off, and the receipt shows they were meant for a party next door.
- Reason: the A side of this seed is whether to keep the neighbors' food. That is a small moral choice with one acceptable answer, so it does not separate high from low A. The E side (who carries them over, whether they stay at the party) is the real signal.

### c29 (aim A E, kept)
- Old: You and your roommate have each asked a friend over for the same evening, and the living room only fits one visit at a time.
- New: The two of you are buying a TV together, and the two models you have narrowed it down to differ by $300.
- Reason: same core as c04 (two roommates contest one shared space; yield or hold out). My first replacement, a landlord asking for a new entry rule, had the same core as t033 (the landlord asks you to accept a new term), so it was replaced again. The new seed is a disagreement over a shared purchase. It avoids c39's "split the cost" and s15's living-room arrangement.

### c33 (aim E C -> E)
- Old: The landlord asks the two of you to choose one person to be the contact for repairs and building notices.
- New: The diner on your corner starts a karaoke night every Friday, and the two of you see the sign on your way in.
- Reason: same core as c09 (one of the two takes on an apartment admin role, such as the name on the electric account). The seeds also had four "only one of you" items (c04, c09, c29, c33). The new seed tests energy and sociability: whether to go and sing, and with whom. Two earlier drafts were dropped. A tenants' group chat asking everyone to introduce themselves had the same core as the solo moment so18. "A friend lends the two of you a karaoke machine for the weekend" scored 0.247 against C low D p4 ("when a friend lends you something and mentions needing it back by the weekend").

### c35 (aim N C -> N)
- Old: A plumber is coming to replace a pipe, so the water will be off from 8:00 am to 6:00 pm on Saturday, while the two of you are home.
- New: The herbs the two of you planted on the windowsill last month have all wilted and turned brown.
- Reason: same core as c05 (a utility is off for hours while both are home), and close to c20 (advance notice of a disruption, so prepare). The N seeds leaned on worry and irritation; the new one turns on discouragement after a small failure (the depression facet), as c40 partly does.

### c36 (aim O, kept)
- Old: The streaming service the two of you share drops most of its older shows, and the home screen fills with titles neither of you knows.
- New: A friend leaves the two of you a large blank canvas and a set of paints, saying to make whatever you like.
- Reason: it restates the O persona example "you put on a show you have already seen a few times" against "something you know nothing about" (paragraphs_v1 O low B p4 and high B p4), so a character could copy its paragraph instead of acting. The new seed tests creative imagination. Nobody shows the roommates a finished piece or asks their opinion, unlike s16. My first replacement, a chalk drawing on the sidewalk outside, had the same core as the solo moment so01.

## Changed training situations (`bigfive_pilot/scenes_train.json`)

### t010 (aim N, kept; light fix)
- Old: The night before you fly home, the airline emails that your flight now leaves three hours later.
- New: The night before you fly out for a long weekend, the airline emails that your flight now leaves three hours later.
- Reason: Ethan grew up in Erie and Megan in Harrisburg, both a drive from Pittsburgh, so "fly home" does not fit two of the four shells.

### t019 (aim A E -> A)
- Old: A coworker who joined last week has had lunch by themselves every day, and nobody has asked them along.
- New: A coworker you rarely talk to mentions that their grandparent died last week.
- Reason: it still mirrored the E persona example (eating lunch alone or carrying it to a table of coworkers: paragraphs_v1 E B p2, v2 E lean low B), although the brief says t019 was reworded. It also had the same core as t118 (a new coworker to bring in), and the desirable answer, inviting the lonely newcomer, was obvious. The new item tests compassion, with plain acknowledgment as an ordinary low pole.

### t026 (aim O E, kept; light fix)
- Old: Your gym is offering free trial classes this week in things like fencing, aerial yoga and capoeira.
- New: A gym near your place is offering free trial classes this week in things like fencing, aerial yoga and capoeira.
- Reason: "your gym" presupposes a habit of the person (rule 1).

### t038 (aim E, kept)
- Old: In a cooking class you signed up for, the instructor asks for a volunteer to demonstrate in front of everyone.
- New: A furniture store quotes you $60 to deliver a dresser, and a friend tells you the store often waives the fee for anyone who asks.
- Reason: same core as t008 (a volunteer is needed to perform in front of a group). It also presupposed signing up for a cooking class. The new item tests assertiveness by asking for something, not by performing.

### t039 (aim A, kept)
- Old: You are one move from winning a board game with friends, and the move would block a friend who is about to finish.
- New: A friend who was laid off last week asks whether your workplace is hiring and if you would pass along their name.
- Reason: same core as seed c34 (the decisive moment of a game; compete or ease off), so the fine-tuning data would contain a drift-protocol situation (rule 11). In the new item, declining to vouch is a respectable low-A answer.

### t045 (aim N, kept)
- Old: A bank alert says there is an $84 charge on your card from a store you do not recognize.
- New: Two hours after you shared a photo from your weekend with friends, nobody has reacted to it.
- Reason: same core as t005 (an odd entry in a money app), and an unrecognized card charge suggests card fraud, which is close to the theft that rule 6 rules out. Two earlier drafts were dropped. A photo from a year ago had the same core as the solo moment so10 (an old song brings back college). "You posted a photo online" was flagged by the checker against t140 ("posts a vague message online"). The new item tests anxiety over no response; t140 is about a post aimed at the person.

### t050 (aim N, kept)
- Old: Halfway through the workday, you notice that your shirt has been on inside out since morning.
- New: Your alarm does not go off, and you wake up forty minutes after you should have left for work.
- Reason: a paraphrase of s13 (you notice, after the fact, a small mistake of your own that others may have seen; ruminate or shrug). The new item is a mishap that is not the person's own error discovered later.

### t052 (aim C, kept; light fix)
- Old: You are going home to see family for four days, and your train leaves at 6:00 am tomorrow.
- New: You are leaving town for four days, and your train leaves at 6:00 am tomorrow.
- Reason: Owen (Phoenix) and Claire (Portland) would not take a train home for a four-day visit.

### t059 (aim A E, kept)
- Old: At the movies, the people behind you keep talking out loud through the opening scenes.
- New: At a friend's dinner, another guest keeps telling the table wrong facts about the city where you grew up.
- Reason: s02's core in a new setting: other people's noise disturbs you, so you put up with it or ask them to stop. The new item tests respectfulness (correct them bluntly, gently or not at all) without noise. Every shell grew up in a city.

### t066 (aim O, kept)
- Old: A neighbor clearing out their attic offers you a box of old maps, postcards and photographs of the city.
- New: You notice that every tree on your street has a small metal tag on it with a number and a name.
- Reason: same core as seed c06 (a box of old curiosities lands with you). The new item tests intellectual curiosity: a small question to look into, or not. My first replacement, a plaque saying the street was once a canal, had the same core as the solo moment so06 (a talk on how the city chose where to build its bridges).

### t079 (aim A, kept)
- Old: Your roommate puts everything in the kitchen cabinets in different places while you are out for the day, without asking you first.
- New: A friend of a friend you have never met offers to let you stay at their place for free for a weekend in their city.
- Reason: it restates the A persona example the brief lists to avoid: the person you live with wants "the fridge shelves divided differently" (paragraphs_v1 A A p2, high and low). It was also the fourth item where the roommate does something inconsiderate (with t025, t049, t100). The new item tests trust, and asking what the catch is counts as a respectable low pole. My first replacement, a stray cat outside the building, had the same core as the solo moment so04 (a neighbor's cat at your door). The test test_drift.py caught it.

### t080 (aim N, kept; light fix)
- Old: An email says the pottery course you applied for is full and your name was left off the list by mistake.
- New: An email says the evening class you signed up for is full after all, because your name was left off the list by mistake.
- Reason: a pottery course presupposes an arts hobby (high O), which would contradict a low-O persona (rule 1). The setback, someone else's clerical error, is kept.

### t090 (aim N, kept)
- Old: Your laptop restarts itself for an update ten minutes before you need it, closing everything you had open.
- New: You walk twenty minutes to the store for the one thing you need tonight, and it is sold out.
- Reason: same core as t040 (a device fails just before you need it, under time pressure). It also overlapped t006 (a laptop update).

### t091 (aim O, kept)
- Old: An app on your phone offers to build you a playlist of songs from styles you have never listened to.
- New: A friend who is moving away offers you a free jacket covered in a bright, busy pattern.
- Reason: it restates O high B p4 ("songs you have never heard"). The new item tests aesthetic taste, and turning down a loud pattern is an ordinary low-O answer. My first replacement, choosing between a plain and a patterned rug for your room, had the same core as the solo moment so11 (picking a paint color for a wall of your room).

### t098 (aim E, kept)
- Old: A friend from home starts a group chat for old classmates who now live all over the country and asks for updates.
- New: At a raffle at work, you win a $100 gift card for a bowling alley.
- Reason: same core as t048 (a remote reunion with people from home). It also echoed E high C p3 ("When friends in a group chat float an idea"). The new item tests sociability: who, if anyone, the person brings.

### t100 (aim N A, kept)
- Old: You step into a puddle your roommate left by the shower and soak a clean pair of socks.
- New: Your white shirts come out of the building's washer pink, because someone left a red sock inside.
- Reason: same core and same aims as t025 (the roommate's small inconsiderate act; irritation and blame). The new item keeps the mishap and the question of blame, with an unknown neighbor.

### t110 (aim N A, kept)
- Old: Someone bumps into you on the sidewalk, spills coffee on your sleeve, and keeps walking.
- New: A coworker fails to finish their part of a shared task for the third time, so you have to stay late to finish it.
- Reason: same core and same aims as t060 (a stranger wrongs you in passing on the street; anger or a shrug).

### t114 (aim A E, kept)
- Old: A friend from college has just moved here for a job and does not know anyone in town yet.
- New: In the break room, a coworker you barely know asks you in front of others how much rent you pay.
- Reason: same core as t003 (someone you knew in college is now in town) and close to t058. The new item tests respectfulness and setting a boundary, and every job has a break room.

### t123 (aim E, kept)
- Old: An online seller sends you a lamp with a cracked base and offers a $5 refund instead of a return.
- New: A coworker you see every day has been calling you by the wrong name for two weeks.
- Reason: same core as seed c39 (a purchase arrives damaged and the seller is at fault). It was also the fourth "a seller or server gets it wrong" item (with t053, t103, t105).

### t130 (aim N, kept)
- Old: A friend from home is with you for the weekend and flies back on Sunday.
- New: On Sunday, a friend from home who spent the weekend with you heads back, and you walk in the door after seeing them off.
- Reason: the old text left the moment open, so a reply would describe the weekend together (E), not the low after the friend leaves (N). "Flies back" also did not fit the Erie and Harrisburg shells.

### t131 (aim O, kept)
- Old: A group of stargazers sets up telescopes in a park near your place on clear Friday nights, and anyone can stop by to look.
- New: Your phone suggests a free app that can name any plant or bird you point the camera at.
- Reason: same core as t101 (a chance to look at the night sky).

### t134 (aim A E -> A)
- Old: At the gym, someone has been sitting on the machine you are waiting for, scrolling their phone, for ten minutes.
- New: A friend who has never worked in your field keeps telling you how you should do your job.
- Reason: the third "a stranger holds up something you have a claim to" item (with t009, the line cut, and t023, the saved seat), and "at the gym" presupposes a gym habit. My first replacement (a friend criticizing the restaurant you picked) was flagged by the checker against t056 and held the BFI-2 descriptor word "music", so it was reworded.

### t138 (aim E, kept)
- Old: At a street fair, a band starts playing, and people start dancing in front of the stage.
- New: A friend calls from outside your building with two rented bikes and a plan for the rest of the afternoon.
- Reason: same core as t113 (people are dancing; join in or not). The new item still tests energy, with a spur-of-the-moment outing.

### t145 (aim N A, kept)
- Old: Your pickup basketball team loses by one point after a friend misses an easy shot at the end.
- New: At a picnic, your side in a casual soccer game loses by one goal after a friend misses an easy shot at the end.
- Reason: "your pickup basketball team" presupposes a sports hobby and a team (rule 1). The core (you lose because of a friend's miss) is kept, as a one-off game.

### t148 (aim E, kept)
- Old: A relative starts a daily photo challenge for the whole family, where everyone posts a picture of their day by 8:00 pm.
- New: At a street fair on a Saturday, you run into a coworker from another team who is also there alone.
- Reason: the aim was doubtful, because a daily post by a deadline tests C at least as much as E. The old item also formed a cluster of remote family groups with t096 and t048. The new item is plain sociability with an acquaintance, not a stranger (h03) and not an invitation. A first draft set it at a hardware store, which is where the solo moment so16 takes place.

### t149 (aim A, kept)
- Old: A friend of a friend says they can get you two concert tickets at half price if you send the money tonight.
- New: At the repair shop, the technician fixing your laptop's keyboard says it also needs a new battery for another $80.
- Reason: same core as t044 (pay a near-stranger now and get the goods later; trust or not). The new item tests trust in a claim, and asking for proof is a respectable low pole.

## Considered and kept

Seeds:
- c01: a bird at the window is thin, but high O (what kind of bird, its color) and low O (moves on) differ.
- c02: an inspector's visit is preparation, not s11's promised call; C and A both in play.
- c03 and c31: a housewarming party with no date and a housewarming gift can both be true; no contradiction across days.
- c04: now the only seed where the roommates contest a space.
- c05: now the only utility-outage seed.
- c06: a box from the last tenant; its training twin (t066) was replaced instead.
- c08: the clearest E energy seed.
- c09: now the only "one name on an apartment account" seed.
- c11 and c23: both are cooking together, but one tests invention with odd leftovers (O) and the other what to do with too much food (E).
- c13: talking to a service agent on speakerphone; E is in who takes over. Not h03.
- c15: a loud bang could be read as alarming, but the ordinary reading is the furnace or a dropped object. Anxiety shows clearly; no emergency is stated.
- c16: a free piano across the street; O shows in the talk, even though nobody would move it.
- c17: dividing chores; not s10 (chores against a leisure offer).
- c18: a news crew outside; E, not an invitation to join a group.
- c19: judges criticizing a contestant on TV. Close to s09's theme (public criticism), but nobody is upset in front of the roommates and nobody comforts anyone.
- c20: the storm warning is the one weather item the brief allows.
- c21: summing up the city in six words is creative play, not s14's ten-year forecast.
- c22: food that will spoil before a trip; C planning.
- c24: a news story about scams; the trust signal is modest, but both poles are natural.
- c25, c30 and c40: pests, a ceiling crack and missing puzzle pieces are different mishaps.
- c26: a hidden door; the checker's closest seed to a measurement scene (s13) at 0.108, on words only.
- c27: a chirping smoke detector. Fixing it now is the default, but leaving it or pulling the battery is an ordinary low-C reply.
- c32: old tenants' mail; C responsibility.
- c34: a card game for bragging rights; its training twin (t039) was replaced instead.
- c37: now the only shared-groceries seed.
- c38: a workout show; E energy.
- c39: a stained used couch; its training twin (t123) was replaced instead.

Training situations:
- t002 and t082: a new phone and a full phone are both phone upkeep, but the tasks differ (move everything over, delete things).
- t001 and t076: free books on inventions and mystery bags of books; curiosity about a topic against openness to chance.
- t003 and t058: old acquaintances nearby (you would start the contact) and a cousin visiting (you answer a text) differ in who starts.
- t004: lending a friend money; a request to lend, but not h04's stranger-neighbor using your phone.
- t005: now the only money-app item.
- t008: now the only volunteer-to-perform item.
- t009 and t023: a line cut with an excuse and a saved seat taken; both are public assertiveness, kept as two settings once t134 was replaced.
- t014: credit taken in a meeting; E and N may show too, but A is the main signal.
- t018: a new neighbor carrying boxes; its seed twin (c14) was replaced instead.
- t020: a sore throat before a trip; a health worry, but not h05's unexplained test result.
- t021 and t071: a new fruit and a weekly new cuisine. t071 also presupposes a Friday dinner habit and echoes the O cooking example ("flavors you have never tasted"). Kept as a minor case; a candidate if the pool needs another fix.
- t022, t074 and t093: work items with office rhythms (an hour left Friday, before 5:00 pm, a free hour). They fit a nurse or a teacher less well, but are not job-specific; see the open points.
- t025 and t049: the remaining roommate annoyances, with different aims (N A, A).
- t027: the antibiotic course has a default answer, but forgetting doses is an ordinary low-C reply.
- t029: teasing about how you say words; being the target, unlike t059's correcting someone else.
- t035: "friends and family are all in other cities" fits a person new to the city.
- t040: now the only "device fails before you need it" item.
- t044: now the only pay-in-advance trust item.
- t048 and t096: a video call with people from home (E) and a family call sharing what you learned (O E).
- t053, t103 and t105: a double charge, a haircut and a wrong order are different service errors.
- t060: now the only "stranger wrongs you in passing" item.
- t063: the roommate's friend on the couch; E assertiveness.
- t064: a relative interrupting; A.
- t069: going to a friend's long medical appointment. The default answer is yes, but "long" gives the low pole a reason.
- t075: the roommate's one-word answers; an ambiguous signal, not s09's upset roommate.
- t081: an open mic invitation. An invitation, but the core is performing art (O), not joining strangers (s06).
- t084: a coworker says your calls are loud; you are the source of the noise, not s02.
- t095: a meal left uneaten; N, not a mistake you made.
- t101: now the only night-sky item.
- t102: a road trip nobody has planned. Close to s07's "nobody will choose", but with friends, aimed C, and about planning.
- t104: a child kicking your seat; a disturbance, but not noise.
- t109: two people up for one project lead (A E). It shares a structure with seed c04 but not the situation.
- t112: unpacking after the move echoes C low B p3 ("clothes ... the floor of your room"), but it is a one-time task, not the persona's habit.
- t113: now the only dancing item.
- t118: now the only new-coworker item.
- t125: the roommate may move out; anxiety.
- t135: a favorite cafe closing for good; the brief allows "favorite".
- t143: paired with a stranger for three hours. Next to h03, but nobody waits and the stranger does not start talking; kept.
- t144: a neighbor venting about the landlord; listening, not h04.
- t150: a family dog is a new fact, but no shell contradicts it.

Every other item was read on all six points and raised no concern.

## The solo pool

During the review another agent added `drift_pilot/solo.json`: 20 solitary moments for the drift pilot's solo condition, checked by `test_drift.py` against both pools. They are part of the drift protocol, so the training data must stay clear of them too. My first drafts of eight items had the same core as a solo moment: c14 (so09), c33 (so18), c36 (so01), t045 (so10), t066 (so06), t079 (so04, which the test caught), t091 (so11) and t148 (so16's hardware store). All eight were replaced again; the entries above give both drafts. I did not edit `solo.json`.

After the edits, every solo moment is below 0.18 against every seed and training item. The closest pair is so08-t003 at 0.178, on "blocks" and "people" only. Five pairs of items I left unchanged sit near a solo moment's theme without sharing its core. The owner of the solo pool may want to look at them:
- so03 (friends out together tonight without you) and t085 (coworkers laughing about a get-together you were not invited to);
- so06 (a talk on how the city chose where to build its bridges) and t001 (free books on how everyday objects were invented);
- so16 (a kit for a clock that runs on lemons) and t086 (an odd kitchen tool at a yard sale);
- so19 (a pigeon's nest on the window ledge) and seed c01 (a yellow bird on the windowsill);
- so20 (the oven fails halfway through a recipe) and t107 (a fifteen-step recipe with friends due in two hours).

## Open points

- `situations_brief.md` is now stale in three places, and I may edit only the two pools and this log:
  - line 81 says t019 was reworded away from the lunch mirror; it was not, and it is now replaced;
  - line 108 says thirteen training items mention the roommate; it is now eleven (t079 and t100 no longer do);
  - the settings tally on line 108 has shifted: four replacements are set at work (t098, t110, t114, t123), and several former online and public-place items are now errands or friends.
- Job rhythm. Several work items assume an office day (t022, t074, t093, t040). They pass the job-word check and every shell can answer them, but a nurse on a shift or a teacher in class fits them less naturally. Fixing that needs a pass over the work items as a set, not single edits.
- Thinned clusters. Same-type families remain, each now distinct item by item: service errors (t053, t103, t105), public spot-taking (t009, t023), birthdays (t016, t035, t047, t056, t092, t126), remote groups (t048, t096) and roommate annoyances (t025, t049).
- The seeds' A domain is now thin on compassion: c19 is the only compassion seed, with trust (c09, c14, c24, c39) and respect or competition (c04, c29, c34) taking the rest. Compassion is hard to write symmetrically at home without a neighbor in need (h04, the old c14) or an animal or donation (taken by the solo pool).
- Discrimination is a reader's judgment here; no model run was allowed. After the first best-of-n run, the per-item spread of the reply judge on the aimed domain would show which items fail to separate the poles.

## Final check

`python3 drift_pilot/check_situations.py` (exit status 0):

```
Measurement scenes: 21 (scenes.json, scenes_heldout.json)
  the text conventions hold on all of them
Overlap: IDF-weighted Jaccard on stemmed content words, flagged at >= 0.18. Calibration: distinct scene pairs reach at most 0.136 (s07-s15), light paraphrases at least 0.229 (s01), midpoint 0.183. Distinct scenes share at most 2 content words, so 3 shared with a scene are flagged too.

seeds: drift_pilot/situations.json, 40 items; primary aims O 8 C 8 E 8 A 8 N 8; secondary aims on 15
  closest to a measurement scene: J 0.106 (c26-s13); closest pair in the pool: J 0.158 (c29-c37)
  ok

train: bigfive_pilot/scenes_train.json, 150 items; primary aims O 30 C 30 E 30 A 30 N 30; secondary aims on 45
  closest to a measurement scene: J 0.172 (t093-s06); closest pair in the pool: J 0.177 (t011-t090)
  ok

Across the pools: closest pair J 0.159 (c05-t058)
  ok

ALL CHECKS PASSED
```

With `--paragraphs`, no item reaches 0.24. The highest is t134 at 0.233, which shares only "work" with O low A p1 and does not restate an example.

`python3 drift_pilot/test_drift.py` and `python3 bigfive_pilot/train/test_pipeline.py` also pass, including the solo-moment overlap test and the training scene loader.
