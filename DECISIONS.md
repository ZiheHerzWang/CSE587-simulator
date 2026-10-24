# Decisions

## Big Five (bigfive_pilot/, 2026-10-22; team decision)

- D7 decided: Big Five (SPEC D7 (a)). The MBTI pilot stays as the methods pilot; its harness is reused.
- Persona calibration targets human-norm percentiles, not the scale midpoint (people also rate themselves above the midpoint on A and C), and is done on the input text and shared preamble, never by rescaling measured scores.
- Every domain always gets text in deployment, including a middle paragraph; an omitted domain shows the model's default (MBTI pilot: J 0.70, T 0.67 with no persona), not the human median.
- The mapping from target percentile to text step is chosen on the scene judge (behavior), with BFI-2 as the second check, because the simulation runs on behavior.
- Instruments (bigfive_pilot/data/, sources in SOURCES.md): BFI-2 items and key from the official Colby form, cross-checked against the item list, the SPSS syntax and the paper's appendix. They are copyright John & Soto (personal and research use; public posting not stated), so bfi2.json is gitignored. IPIP-50 Big-Five Factor Markers are public domain.
- Norms: BFI-2 from Soto (2019) Suppl. Table S2, US ages 18-25, n = 3,055 (no published norms for exactly 20-30). IPIP-50 computed from the Open-Source Psychometrics BIG5 data, ages 20-30, n = 7,900, the only IPIP-50 set with age.
- Paragraphs: one Claude (Opus 5.5) writer and one adversarial checker per domain (writing_brief.md, checker_brief.md).
  - Writers never saw the items.
  - Each checker first rated its 18 texts blind on all five domains. The ladder rose step by step in both versions of every domain; M was 50-55 except C (42-45, tilted low on purpose by its writer, then made neutral). No off-domain rating moved more than 15 points from 50.
  - The blind check is weak, because the nested parts make the length give away the step and checker and writer are the same family. The scene judge is the real test.
  - paragraphs_v1 = checker revisions plus three item-echo fixes (paragraphs_v1/LINT.md); drafts are kept unchanged.
- Scene s10 reworded: the original ("the weekend's dishes are still in the sink") presupposed low C and contradicted high-C text.
- Smoke test (job 23113501, 2 profiles, 4 x A40):
  - All questionnaire, scene and Qwen-judge replies parsed, and behavior followed the persona.
  - Too slow: 48 character calls took about 20 minutes and 6 judge calls about 16 minutes, because transformers fell back to the reference Gated DeltaNet kernels. flash-linear-attention 0.6.0 (with fla-core, einops; torch and transformers unchanged) was installed into envs/qwen36.
  - Gemma was still loading at the time limit.
- Smoke test 2 (job 23146261, 1 profile):
  - flash-linear-attention was active (its fallback warnings gone), but the run was no faster: 24 calls took about 30 minutes, about 3.6 s per decode step against about 0.2 s in mbti_pilot on the same A40 partition.
  - sacct shows our processes nearly idle on CPU (3.5-5.5 min of CPU in 55 min, against 51 in mbti_pilot's job), so the job waits on something rather than computing.
  - calib.py now prints per-batch timings, dumps Python stacks every 5 minutes, and stops after 3 batches below 10 generated tokens/s, so a slow full run does not spend its 16 hours.
  - Triton, inductor and torch caches are moved off the home NFS, as mbti_pilot's job set them.
  - Diagnostic smoke tests run on A40 and A100 interactive.
- Likely cause: our Python env sits on Lustre (/scratch), while mbti_pilot's torch came from the home NFS. With CUDA's lazy module loading, each new kernel shape pages code in from the multi-GB CUDA libraries there; mbti_pilot's own GPU diagnostic once caught python in cl_sync_io_wait with the GPUs at 0%. The transformers path now sets CUDA_MODULE_LOADING=EAGER.
- vLLM (SPEC D5 (c)) is the default engine from now on:
  - Env: vLLM 0.32.0 (torch 2.13.0 cu13, transformers 5.19.0), installed with uv at /work/nvme/bbmr/kseo1/envs/vllm. The GPU nodes' driver (595.71) supports CUDA 13.
  - Settings: tensor parallel over the job's GPUs, generation_config="vllm" so the checkpoint's sampling defaults never fill unset fields, language_model_only.
  - Prompts are rendered with the same chat-template call as the transformers path.
  - calib.py re-executes itself with the env matching --engine, so job scripts queued earlier with the transformers env still work.
- A40 diagnostic (job 23159628):
  - Loading Qwen from the HDD tier took 1,941 s (4-6 min on other days).
  - The first batch ran at 1.95 s/step and the second at 0.14 s/step, mbti_pilot's speed. Compute is fine; Lustre I/O stalls loading and first-use kernels.
  - Qwen was copied to /work/nvme/bbmr/kseo1/models/qwen36-35b-a3b; all 40 file sizes match mbti_pilot's installation.json.
- The first vLLM env was built on the system miniforge Python 3.12. Its sqlite3 needs a newer libstdc++ than the GPU nodes have, so it failed on import. It was rebuilt on a uv-managed standalone CPython 3.12.15 (/work/nvme/bbmr/kseo1/uv-python).
- First vLLM run (job 23159629, A100):
  - Weights loaded in 346 s from the flash tier and torch.compile took 40 s; its cache is kept under /work/nvme/bbmr/kseo1/cache/vllm.
  - CUDA graph capture then failed in vLLM's custom all-reduce ("custom_all_reduce.cuh:164 invalid argument", a CUDA IPC failure), so disable_custom_all_reduce=True falls back to NCCL.
- Next vLLM runs (jobs 23160416 and 23161083):
  - Both failed at warm-up: FlashInfer's top-k/top-p sampler is JIT-compiled there and found no ninja, since the env is never activated. VLLM_USE_FLASHINFER_SAMPLER=0 switches to vLLM's PyTorch sampler.
  - The env's bin is now on PATH and FlashInfer's cache is on the flash tier, in case another kernel builds.
  - calib.slurm had always passed --batch 16; it now passes a batch only when BATCH is set, so vLLM gets 512.
  - The rerun (job 23163661, A40) finished the Qwen judge calls.
- Scene prompt: added "Describe only what you do and say, as it happens; do not explain your reasons or describe what kind of person you are". In the smoke test, replies restated or explained the persona; the verbatim 4-gram copy rate was 4.8%, and the paraphrased self-description was the larger part. The first smoke results are kept in results/smoke.jsonl and are not mixed with later runs.

## MBTI persona pilot (mbti_pilot/, 2026-10-09)

- Run before M1 at the team's request; kept in `mbti_pilot/`, outside the M1 layout, because it tests MBTI, not the Big Five design.
- Model: Qwen3.6-35B-A3B (already on disk, revision 995ad96) instead of the README default 27B; run with transformers, since the system vLLM 0.13 is too old for Qwen3.6.
- Targets: 16 types x 2; each dimension's lean drawn uniform on [0.55, 0.95] (seed 587), so no target sits at the 0.5 boundary; shells assigned so each shell gets each letter equally often.
- Stories: written by Claude (Opus 5.5) from the targets before the OEJTS items were opened; blinding is partial because the item list was already known from pretraining.
- OEJTS scoring key: the official 1.2 PDF returns 404; item signs follow the item text, and each scale's constant then gives exactly 8..40 with cutoff 24 (Q9 "chaotic/organized" counts against P).
- Only the 32 OEJTS 1.2 items are used; the online test's 28 rotating part-2 items are research items with no scoring key.
- A 0-1 value of exactly 0.5 counts as no letter (wrong); the official rule gives I/S/F/J at a tie. They differ only at a raw score of exactly 24.
- Scene 6 ("how things have been going since you moved") added to the five README 12 scenes, because none of those five probes N vs S.
- Judge: the same model, greedy, with no persona; a same-model judge may share the model's own stereotypes and overstate agreement.
- Sampling: temperature 0.8 (README 9.1) with the checkpoint's top_p 0.95 and top_k 20; outputs are not bit-reproducible after a resume, since batch composition changes.
- Story judge (added while job 22783779 ran): the same judge also reads each story directly, so a low scene-judge score can be split into "acting failed" vs "judge cannot read type".

## Writing-strength pilot (mbti_pilot/run_dose.py, 2026-10-09)

- Persona text for this pilot is composed from nested paragraphs (paragraphs.json): per pole, two versions, level k = first k parts. Written by Claude subagents (one writer, one adversarial checker per dimension); 7 sentences were reworded by hand to pass the item-echo lint.
- Item-echo lint: a sentence fails if it contains every content word of any OEJTS statement. Some flags were coincidental word overlaps; all were reworded so the lint stays strict.
- Questionnaire v2: each item shows "1 = X | 5 = Y" and the two statements swap sides at random per item and administration (seeded by job id); scoring undoes the swap. Sampling is unchanged from v1 (0.8 / 0.95 / 20) so the format effect is not mixed with a sampling change.
- Six new scenes (two each for J/P, T/F, N/S); the judge reads all twelve. The v1 stories get only the six new scenes; their first six replies are reused from results/raw.jsonl.
- Dose design: 160 personas; per dimension, independently, 32 omit it (level 0) and 16 get each pole x level 1-4 (8 per version); shells 40 each; paragraph order shuffled per persona. Questionnaire twice per dose persona (three times for the v1 stories, for comparison with v1).
- "Lowest level" = the lowest level from which that level and every stronger level clear 0.9 on the point estimate. With 16 per cell, 15/16 has a Wilson lower bound of about 0.72, so treat the threshold as approximate.
- Run on 4 GPUs with batch 16 (more memory per card than the 2-GPU job that ran out of memory at batch 16).
- Length control (added before the dose job was submitted): 32 more personas with every dimension at level 2, each followed by one of four personality-neutral filler paragraphs about the apartment and neighborhood (112-118 tokens each; the mean level 2 to level 4 gap is 110). The filler is identical for everyone, so it can only change length, not favor a pole. Separates "more tokens" from "stronger content" in the level effect.

## Duo pilot (duo_pilot/, 2026-10-10)

- A two-person, two-day pilot outside the M1 layout, like mbti_pilot: Ethan-Claire and Owen-Megan, 3 seeds each, plus one day-1 control per pair without persona text or speech instruction (C37).
- The simulation may run before the probes, at the user's request; the C35 order (probes first, revise prompts if A or C fails) is then applied before any later run.
- Prompt order: body words and last meal, then time, place and who is around (C22); yesterday's reflection ends the shared header instead of following the current conversation, so every prompt kind has one header.
- The current conversation is shown as a block with the character's own private reactions inline before each of their lines, and is left out of the history, so nothing appears twice; the other person's reactions are never shown (C22).
- Brought pantry food (noodles, toast, pasta with jar sauce) takes its listed ticks including eating; home meals are eaten in the kitchen/living room (C02 is ambiguous on the +1 eating tick).
- "Cook together" is dropped as a joint activity; cooking for both (including Owen's pasta with jar sauce) covers shared home cooking.
- Cook-for-both by text is offered only for dishes with 2+ prep ticks, so a text answer can arrive before the food is ready; if the invitee is not home and free when it is, the cook eats and keeps the second serving (logged shared_meal_missed).
- Order-for-both accepted after the food has arrived: the shared meal starts at the next tick.
- A planned meal at home: the food choice is that tick's one action prompt (C19), so such a plan is missed only when the two are not both home and free; other plans start the shared activity and ping both, and leaving it that tick logs plan_missed (the simplest version the code review accepted).
- When one person leaves a shared meal, the other finishes their food alone; other shared activities end for both.
- Invitation times between half hours round up to the next half hour; a plan accepted at or after its time starts at the next tick; one that would start after 23:00 is logged missed.
- A text thread gets one reply per tick and ends when a reply says CONTINUE: no; a text to someone asleep is shown at 09:00, and an invitation in it stays answerable only if its time has not passed.
- A SAY given with an action that takes the speaker away is a parting line the other hears ("X, as they left"), with no conversation or rating.
- Offered food tastes as it did to the giver when its quality is known (a cooked leftover, a delivered dish); offered brought food uses the bought-food row (C18).
- Shopping together gives each person their own groceries.
- An item given away by this tick's ALSO and then chosen as the main action logs blocked (C01) and leaves the current activity unchanged.
- Every result folder records the code hashes, sampling, and the model revision read from the download metadata (config.json.metadata; 995ad96).
- Persona strength for the duo is level 4 for every written pole (world.LEVEL): in the dose pilot's scene judge, E and P first reach 0.9 at level 4 (E 0.81→0.94, P 0.81→1.00 from level 3), I and J already at level 1; one level for everyone keeps persona length equal across characters (a filler of equal length did not help, so the gain is content, not tokens).

## Duo pilot v2 (duo_v2/, 2026-10-10; user decision: follow Generative Agents for events, schedules, memory and time)

- v2 is a separate folder, so v1's queued jobs keep replaying their logs against unchanged code.
- One step is 10 game seconds (the town's sec_per_step); game time is not tied to wall time. v1's per-tick body rates apply per step times 10/1800; mood relaxes by 1 - 0.9^(1/180) per step.
- Four days, Sat-Tue: day 3 is Labor Day; day 4 work as in README 5.2 (Ethan works from home Tuesday, Megan remote, Claire at school 6:45-16:00); Owen's first shift is assumed to be Tuesday until his M0 rota exists; whoever is at work at 12:00 eats lunch there.
- Wake time is the character's WAKE at bedtime, clamped to 6:00-11:00 and to 45 minutes (30 at home) before an early first fixed item; sleep quality loses 4 per hour under 7.5 hours of sleep.
- Conversation length is the sum of the characters' PAUSE (clamped 0-60 s) and TAKES (clamped to 0.5-2x words at 170 per minute, the LDC telephone-corpus mean of about 173); the conversation is generated whole, as in the town, and both are busy talking for its length; the line cap is 30.
- A pause of 3 s or more is shown to the listener; 10 s or more as a long pause.
- Text replies: written when read, sent REPLY_IN minutes later (0-240); ACCEPT counts on arrival; an empty text is no reply.
- The town's daily plan and hourly schedule are one call (TODAY plus timed menu activities); unknown activities become "other"; the program fits items around fixed and agreed ones.
- Plan items for free time, unpacking, naps, exercise and shopping start without a call when no need is extreme and mood is not bad; other items prompt with the item shown; plan length sets only free time, unpacking and nap lengths.
- A deviation or a missed item triggers a plan revision at most once an hour (the town revises after every reaction).
- The town's decomposition applies to activities of 1-3 hours, as narration only.
- Reactions are folded into the decision prompt ("continue" first) instead of the town's yes/no decide_to_talk call.
- Prompt triggers: presence changes at most every 10 minutes, a text that starts a thread or carries an invitation, an idle character after 10 minutes, unmet needs every hour (counted from any prompt that showed them, busy or not), at most one decision per step plus one after moving within the apartment; v1's hourly rule is dropped.
- Memory importance comes from the character's model for every node, with the town's event or chat anchors and the persona first; plan nodes are 5 (town); an unparsable rating falls back to 3.
- Retrieval uses the paper's formula, not the released code (whose recency is inverted and weights are 0.5/3/2), with README 8's 12 memories, 6 newest observations and at most 3 reflections; measurement calls retrieve read-only.
- One memory node per conversation (one's own view, own reactions inline), as the town keeps one chat node per conversation; long memories are shown with their middle cut at 600 characters.
- Embeddings: bge-m3 rev 5617a9f dense CLS vectors, fp16 on GPU 0, rounded to 4 decimals and logged with the model calls, so live runs and replays use identical vectors.
- Reflection fires when importance since the last one reaches 150 (paper): 3 questions, then up to 5 insights per question, each citing its evidence; insights with no valid citation are dropped.
- The nightly call replaces v1's reflection: up to 3 thoughts, ABOUT the roommate, STATUS (the town's "currently", shown next morning), WAKE.
- Events: the pre-move-in chat and move-in facts are fixed-text seed memories at arrival (no model rewrite); no inner-voice input; object state stays program-owned (user, 2026-10-10).
- The persona states each character's work week (README 5.2), since day 4 is a work day.
- Review fixes (2026-10-10): a 'now' plan agreed in a talk, or due during a talk or call, starts when the talk or call ends; food or a delivery ready during a talk is shared anyway, and the talk goes on.
- A work block broken for something else (a meal, a talk) resumes by itself when that activity ends; an agreed plan that cannot start is marked missed in both plans.
- Decomposition steps are the actor's own words, so only the actor sees them; the other sees the activity.
- Texts keep one open thread between the two (a phone keeps one chat): a decision MESSAGE joins it, and replies in it do not prompt a decision; it closes at CONTINUE: no or 30 lines. v1's 'one reply per tick' and 'shown at 09:00' do not apply (texts to a sleeper are shown at waking).
- Cook-for-both by text: with REPLY_IN up to 240 minutes, an answer can now arrive after the food is ready; it is then too late (the cook eats; reply_too_late).
- Plan items: moving within the apartment defers judging the item to the decision after the move; any food action keeps an item to eat; am/pm times are read; an overlapping item starts after everything before it; a reply with no schedule lines is asked again.
- The latest wake before an early fixed item can be under 6:00 (Owen's Tuesday shift: 5:45); the obligation wins over the 6:00 floor.
- Sleep (user, 2026-10-10; replaces 23:30 bedtime, WAKE clamps and the 1-hour nap cap): a program sleep pressure (+1 per hour awake, -2 per hour asleep) plus a daily rhythm (3 x cos, sleepiest at 04:00) gives felt sleepiness, shown as a bit sleepy / sleepy / very sleepy (12 / 15 / 17).
- Sleep is offered in one's own room when a bit sleepy or tired, and at least 3 hours after the last sleep; from 20:00 to 06:00 it is the night's sleep, otherwise a nap (on its own until the pressure is gone, at most 2 hours, or an alarm the character writes).
- Night sleep lasts the person's need (one draw in 7-8 h per person and run) unless the alarm chosen in the nightly call rings first; the nightly call shows the next day's fixed and agreed items and the time they would wake on their own.
- Woken before the need is met: -10 morning energy per missing hour, and the sleep-quality term counts from the need. An obligation that starts while the person is asleep is missed (the nightly call says so).
- Safety limits: at sleepiness 20 a person at home falls asleep; anyone still up at 06:00 without having slept goes to bed; after the last day the run ends when both have gone to bed, at the latest 06:00 the next morning.
- Menu order (user, 2026-10-10): options within each action and the ALSO list are shuffled per decision with a seeded generator ('continue' stays first); v1 chose the first-listed free-time option 80% of the time (164 of 206).
- Repeats (user report on v1 ethan_claire_s2, 2026-10-10): an invitation by text and a MESSAGE to the same person are sent as one text; a text repeating (>= 0.9 similar) one the same person sent the roommate in the last 12 h is dropped and logged; a timed invitation identical to one still pending or accepted is not sent again, and the inviter is reminded.
- Giving style (user, 2026-10-10): two persona paragraphs per person, one pole of each axis drawn per person and run (seeded): generosity (shares readily / keeps track of what is theirs) and scorekeeping (owes and expects favors back, stops asking after repeated no's / does not keep score). Written by Claude, frozen in world.GIVING; after Clark & Mills and Perugini et al. 2003. Controls have none; the probes use none, so their prompts are unchanged.
- No program 'between you two' ledger in prompts (user, 2026-10-10): what was offered, accepted or declined reaches a character only through memory retrieval, as in the town.

## Couple pilot (duo_couple/, 2026-10-10; user: test life after getting together now, in parallel with v2)

- A copy of duo_v2, so the running v2 jobs replay unchanged; Sat Oct 3 - Mon Oct 5, both at home at 9:00, a couple since Sep 21 (shared program-written history, same facts for both).
- Relationship line in every prompt: caring about the other and having one's own needs and limits, not always putting the other first (user's point; also counters default agreeableness).
- Couple acts: bring up / apologize (need SAY; talk or text), affection (together only), end (one person), get back together (invitation, both); each logged with mood, energy, hunger, sleepiness and the other's mood.
- Nightly survey adds relationship satisfaction and annoyance (1-7, labelled). 2 pairs x 2 seeds, no probes or controls, A40 interactive.
- The rent-doubling idea (no couple by day 48) is set aside for now (user, 2026-10-10).
- Couple-pilot review (user, 2026-10-11; both engines): choosing the activity one is already doing goes on with it (Owen chose 'cook chili' six times in two hours, each restart re-sent the invitation); after a talk only an idle person is asked what next (half the talks had started within 5 minutes of the last); the same item is offered again only after 2 hours (32 offers in one run). Stub runs: back-to-back talks 32 -> 13, restarts 55 -> 34, offers 97 -> 74.
- Couple round 2 (user, 2026-10-11): couple activities (cuddle and watch, dates at the three places, an evening in one's room) and small acts (something sweet, a note, a cup of tea); romance paragraphs rewritten for the couple stage from each person's existing traits (no gender rules); partner speech with room for affection and edge; 'Lately with X' = up to 3 facts from the last 24 h (declined or unanswered invitation, missed agreed plan, left a shared activity, text back after 1 h+, noise at night). No drawn conflict style (user did not pick it). Round 1 kept in results_r1/ with its code.
- Invitation cooldown (user, 2026-10-11; both engines): an invitation is off the menu while the same one is unanswered, for an hour after it was made, and for two hours after it was accepted. Couple round 1: 61 of 133 invitations repeated one from the last 3 hours (27 after a no, 15 after a yes, 14 while unanswered).
- Couple round 2, closeness (user: 'they talk like they barely know each other'; round 1: thanks in 18% of lines, pet names in 0%): each person gets 'How the two of you are together' (pet names, teasing, asking straight out without polite thank-yous, two recent close moments in shared places), the same facts from each side; speech adds 'now that you know each other well'.
- Full meal (user review, 2026-10-11; both engines): a meal with satiety 60 leaves hunger at 10 at most, however hungry one was before (v1 Claire: 100 - 60 = 40 after a whole pizza, 'a little hungry', ordered pad thai half an hour later; 18% of meals were followed by another within an hour in v1 and in couple round 1). Light meals and snacks unchanged.
- Thought copying: 19% of v1 thoughts repeated or nearly repeated an earlier one (v1 listed all of today's thoughts in every prompt); 2% in couple round 1 with v2's retrieval, same model, thinking off. No change.

## Duo town (duo_town/, 2026-10-11; user: "characters decide for themselves, like the town")

- Changes the README core rule for the duo pilots: the program no longer offers a menu of actions or owns objects. It keeps the clock, places, same-space perception, the body as feelings, and measurements; characters write free-form schedule lines (place, what, type) and react to what they perceive. The four-person engine (M1) is unaffected.
- Kept from Smallville: 10-s step; perception only in one's own space, an event among one's newest 5 is not perceived again; reaction only on something new (an event about the other, or a feeling reaching a level); whole conversation in one step, at most 16 lines; no new chat between the two for 800 steps (about 2.2 h) after one ends; both revise the rest of their day after a talk; items of 1-3 hours are decomposed; plans stored as memories with importance 5; reflection at 150.
- Dropped from Smallville: the 23:00 no-chat gate (an artifact of its hourly schedule ending at 23:00).
- Feelings never force anything (user): no forced bathroom trip (the bladder stays at 100 and is felt as urgent), no falling asleep at a threshold, no going to bed at 06:00. Only the run end puts anyone still up to bed (LAST_NIGHT_CAP).
- An action's type drives the feelings, in proportion to how much of it was done: eat 60 hunger (a whole meal leaves at most 10), snack 20, drink -45 thirst (coffee +15 energy, late coffee hurts sleep), bathroom empties the bladder, exercise costs energy and lifts mood, work costs 1.5 energy per tick.
- Plans: lines that do not resolve are dropped; an overlapping item starts when the earlier one ends; a gap is filled by the earlier item; the first item starts now if nothing is running; a failed plan call keeps the old plan and is retried after 10 minutes at the earliest; a gap of up to 15 minutes is skipped.
- Places: your room, the other's room, the kitchen/living room, or out: <where>; two outings whose names contain one another's words are the same place; "out" with no place is never shared.
- A change (react NOW, or NOW in a text reply) starts at once; the interrupted item resumes afterwards if it had time left. A SAY given with a change is heard by the other if present and opens no conversation.
- Sleep: an item of type sleep at night (or 4 hours or longer) starts the night; the nightly call (thoughts, STATUS, ALARM, three surveys) is kept from v2, so the plan's wake time is not used. A nap ends with its item.
- Decomposition steps are shown to the actor only (duo v2); the other perceives the item.
- Texts: v2 threads without invitations; the last text of a thread (or a reply to one) leads its writer and reader to revise the rest of the day.
- Survey adds "what are you and X to each other" (1 strangers ... 6 a couple) in both scenarios; the couple scenario keeps satisfaction and annoyance.
- Couple scenario: both start in their own rooms at 9:00 (round 1 started both in the kitchen/living room); the "a couple since Sep 21" line is part of the persona as the starting fact, and later changes live only in memory and the nightly STATUS.
- Noise during sleep is not modelled (no noisy flag on free-form actions).

### Duo town round 2 (2026-10-11; user stopped round 1 to fix, results kept in duo_town/results_r1/)

- Schedule lines need a valid type; a reply with an untyped line is asked again (round 1: 82 of 252 meal lines untyped or 'other', so the meal did not reduce hunger).
- The town's 800-step chat buffer is removed (user: no program cooldowns); both see when they last talked; back-to-back talks are counted in the report.
- The strangers' speech line no longer says "Most people are polite but brief with someone they will live with" (round 1: every stranger conversation ended after two lines).
- Phone in hand (an activity mentioning texting, messaging or the phone) asks once at its start whether to text someone; nothing is sent unless the character writes it.
- Going back to bed within 3 hours of waking from the night continues that night (ends with its item; no second nightly call).
- Usual sleep times per shell, by job (world.SLEEP_HABIT), in the persona as information.
