# Couple pilot: the duo v2 engine, starting with the two as a couple

The user's question (2026-10-10): once two people are together, does caring for the other while also caring for oneself produce real friction, especially when someone is in a bad state and has to deal with the relationship? This folder is a copy of `../duo_v2/` (sleep, plans, memory, giving style, 10-second steps), kept separate so the running v2 jobs replay against unchanged code. Everything not listed here is as in `../duo_v2/DESIGN.md`.

## Start

- Saturday, October 3 to Monday, October 5 (a weekend, then a work day: Owen's shift, Claire at school, Ethan at the office, Megan remote). Both are at home at 9:00; nothing to unpack; each has some groceries.
- They moved in as strangers on September 5 and became a couple on Monday, September 21. The history is one program-written paragraph, the same facts for both, in the persona and as a seed memory (Ethan and Claire: board games, a first date at the taco place; Owen and Megan: cooking, the ramen place).
- Every prompt carries a relationship line. While they are a couple: "You and X have been a couple since September 21. You care about X and want this to work. You also have your own needs, plans and limits, and you do not always put X first." The second half is the user's point that both are needed for friction; it also works against the model's habit of always giving in.
- Speech is to a partner, not to a new roommate. Day-2 family contacts are kept (Ethan's mother still asks whether he has met anyone).

## The couple's acts

| Act | Needs | Effect |
| --- | --- | --- |
| bring up something that bothers you | SAY | Opens a talk (or a text if apart) |
| apologize | SAY | Opens a talk or a text |
| show affection (a hug or a kiss) | being together | The other is told; romance stays non-explicit |
| end the relationship | SAY | One person is enough (README 7.6) |
| ask to get back together | SAY | An invitation; both must agree |

Each act is logged with the actor's mood, energy, hunger and sleepiness and the other's mood, so the report can compare the mood at a complaint with the person's usual mood. Nothing tells them to argue: friction has to come from the program's ordinary state (one up late with the TV while the other sleeps, a work day against an invitation, a slow text reply, a parent's question, hunger and sleepiness).

## Measures

Nightly surveys add two items: satisfaction with the relationship and how annoyed one is with the other (1-7, labelled). The report lists each person's acts, their mood when bringing something up against their mean awake mood, and the nightly satisfaction and annoyance.

## Running

2 pairs x 2 seeds, three days, no probes or controls, on the A40 interactive partition (the v2 jobs use the A100 one):

```bash
cd /scratch/bbmr/zwang60/w2v_video/CSE587/project
RELAY=/scratch/bbmr/zwang60/w2v_video/IST574/slurm/relay_until_done.sh
MAX_JOBS=30 nohup bash $RELAY gpuA40x4-interactive $PWD/duo_couple/run_couple.slurm $PWD/duo_couple/results/sims.DONE > duo_couple/relay_sims.log 2>&1 &
```

Tests: `test_couple.py` (6 tests, stub models).

## Round 2 (user review, 2026-10-11)

Round 1 (`results_r1/`, with its code in `results_r1/code/`) did not read like a couple: no affection, roommate activities, food talk in a third to two fifths of the lines, and annoyance that stayed unspoken. Besides the engine fixes shared with v2 (no restart of what one is already doing, no re-prompt of busy people after a talk, no re-offering within 2 hours), round 2 adds:

- Couple activities: cuddle on the couch and watch something, go out on a date at one of the three places, spend the evening together in one's room (a shared activity there; romance stays non-explicit). Small acts: say something sweet (talk or text), leave a sweet note, make the other a cup of tea (together).
- Each person's romance paragraph is rewritten for the couple stage from the same traits (Ethan shows it by doing things and goes quiet when hurt; Claire wants it fun and gets sharp if something keeps happening; Owen keeps it light and needs his own time; Megan wants steady attention and says calmly when she is hurt). Differences come from the people as written, not from rules about gender.
- Speech: "the way you really talk to someone you are dating and into: casual and natural, with whatever affection, teasing or edge you feel at the moment".
- "Lately with X": facts the person saw in the last 24 hours, at most three: X turned down your invitation, did not answer it, was not there for something agreed, stopped a shared activity partway, took an hour or more to text back, or kept you up with noise. Facts only; the character decides what they mean.

- Closeness: round 1 had thanks in 18% of lines and pet names in none, so each persona adds how the two are together (pet names, teasing, asking straight out without polite thank-yous, two recent close moments), the same facts from each side.
- Invitations (both engines): an invitation is off the menu while the same one is unanswered, for an hour after it was made, and for two hours after it was accepted (round 1: 46% of invitations repeated one from the last three hours).

Run round 2 with the same command; it writes `results/` again.
