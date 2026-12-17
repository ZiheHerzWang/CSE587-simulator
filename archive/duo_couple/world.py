"""Fixed world for the couple pilot (a copy of duo pilot v2 that starts with the two as a couple, user 2026-10-10): characters, food, drinks, four days of schedule, and the time constants of
the 10-second engine. Numbers are defaults (DESIGN.md); v1 values are per 30-minute tick and TICK converts them."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "mbti_pilot"))
from run_pilot import SHELLS  # noqa: E402  (README 5.2 shell facts, one source)

PARAGRAPHS = json.loads((HERE.parents[1] / "mbti_pilot" / "paragraphs.json").read_text())
LEVEL = 4  # dose pilot 2026-10-10: E and P reach 0.9 in judged behavior only at level 4 (README D8)

# The cast table of 2026-10-09: only these letters are fixed; T/F and S/N are not written.
LETTERS = {"Ethan": "IJ", "Owen": "EJ", "Megan": "IJ", "Claire": "IP"}
DIM_OF = {"E": "E", "I": "E", "J": "J", "P": "J"}

ROMANCE = {
    "Ethan": "Your parents call every Sunday evening, and for months your mom has asked each time whether you have met "
             "anyone yet; your cousin's engagement made it worse. You laugh it off on the phone, but you do want a "
             "serious relationship, one that could lead to marriage in a few years, and you think about it more than "
             "you admit. You are not smooth with women. When you like someone, you show it by doing practical things "
             "for them, like carrying boxes or fixing a wobbly shelf, rather than by flirting. Your compliments come "
             "out stiff or too literal, and you often miss hints until much later.",
    "Owen": "Flirting comes easily to you. You tease lightly, notice small things about people and mention them, and "
            "you can usually make someone laugh within a few minutes of meeting them. Right now you want to date and "
            "have fun; you are not thinking about marriage or anything long-term, and you are honest with yourself "
            "about that. Your parents never ask about your love life.",
    "Megan": "You would like a real relationship someday, not a fling. When a man flirts very smoothly, part of you "
             "enjoys it, but you start to wonder how many other women he talks to like that, and you trust him less. "
             "Steady, sincere attention that stays the same over time wins you over, slowly. Your family is close "
             "but never asks about your dating life.",
    "Claire": "You are not looking for anything serious right now; you would rather see what happens. For you to be "
              "interested in someone romantically there has to be a spark: playful teasing, some confidence, a man "
              "who makes the first move. Kind but careful, overly polite men bore you, even when you like them as "
              "people; you file them as friends. Your mom and stepfather do not ask about your love life.",
}

# How a person gives and keeps score (user, 2026-10-10): two axes, one pole each drawn per person and run. After Clark
# & Mills (exchange vs communal orientation) and Perugini et al. 2003 (personal norm of reciprocity). Written like the
# persona paragraphs: concrete habits, no trait words, no new people, places or past events.
GIVING = {
    "generosity": {
        "high": "When you make or order food, you tend to get enough to share and offer some without thinking twice. If "
                "someone needs a hand carrying, fixing or finding something, you help, even when it takes a chunk of your "
                "evening. When a bill is split, you would rather round up than go over a couple of dollars. People can "
                "borrow your things, and you rarely ask when you will get them back. Paying for someone's coffee feels "
                "good to you, not like a loss.",
        "low": "You keep track of what is yours: the food you bought, the groceries you paid for, the things you brought. "
               "You do not usually offer what you cooked or ordered unless someone asks, and you notice when something of "
               "yours gets used without asking. Before you agree to help with something that takes real time, you think "
               "about whether it is worth it to you. When a bill is split, you check that everyone pays exactly their "
               "part. Lending your things makes you uneasy until they come back.",
    },
    "scorekeeping": {
        "high": "You remember who has done what for whom. When someone does something for you, you feel you owe them until "
                "you have done something of about the same size in return, and you look for the chance. When you do "
                "something for someone, you expect it to come back sooner or later, and it stays with you when it does "
                "not. If you ask someone to do something with you a few times and they keep saying no without ever asking "
                "you back, you take the hint and stop asking. Things feel right to you when they come out even.",
        "low": "You do not keep score between people. A small favor is just a small favor, whether you are doing it or "
               "getting it; you do not feel you owe anything for one, and you do not expect anything back for yours. If "
               "you offer something and the other person says no, you do not take it personally, and you may offer again "
               "another time. You would rather things be easy between people than exactly even.",
    },
}

# Free-time activities: (description, place, ticks, noisy). Built from shell interests (README 5.2, D11).
FREE_TIME = {
    "Ethan": [("scroll on your phone", "room", 1, False), ("play a video game", "room", 2, True),
              ("watch Steelers highlights on the TV", "common", 2, True),
              ("text a friend or your sister", "room", 1, False), ("read", "room", 2, False),
              ("play a board game app", "room", 1, False)],
    "Owen": [("watch football on the TV", "common", 3, True), ("scroll on your phone", "room", 1, False),
             ("call a friend back home", "room", 1, True), ("look up a new recipe to try", "common", 1, False),
             ("play a video game", "room", 2, True), ("listen to music", "room", 1, True)],
    "Megan": [("listen to a true-crime podcast", "room", 2, False), ("watch a show", "common", 2, True),
              ("scroll on your phone", "room", 1, False), ("text your family", "room", 1, False),
              ("look up a new recipe to try", "common", 1, False), ("read", "room", 2, False)],
    "Claire": [("listen to a true-crime podcast", "room", 2, False), ("do a puzzle app", "room", 1, False),
               ("scroll on your phone", "room", 1, False), ("read", "room", 2, False),
               ("text friends back in Portland", "room", 1, False), ("watch a show", "common", 2, True)],
}
CLIMBERS = {"Owen", "Claire"}
COOKS = {"Owen", "Megan"}  # cooking is among their interests: better results

# Food: name -> (kind, satiety, ticks). Satiety classes: snack 20, light meal 40, meal 60 (DESIGN.md).
# kind: snack (ALSO, instant), own (brought, eat in place), cook (needs servings; ticks = prep, +1 eating tick),
# delivery (arrives next tick, 1 eating tick), out (a place nearby; ticks away, walking included).
FOOD = {
    "crackers": ("snack", 20, 0), "granola bar": ("snack", 20, 0), "fruit": ("snack", 20, 0),
    "instant noodles": ("own", 40, 1), "peanut butter toast": ("own", 40, 1), "pasta with jar sauce": ("own", 60, 2),
    "pasta": ("cook", 60, 2), "stir-fry": ("cook", 60, 2), "chili": ("cook", 60, 3), "omelet": ("cook", 40, 1),
    "grilled cheese": ("cook", 40, 1), "salad": ("cook", 40, 1),
    "pizza": ("delivery", 60, 1), "pad thai": ("delivery", 60, 1), "burger and fries": ("delivery", 60, 1),
    "sushi": ("delivery", 60, 1), "burrito bowl": ("delivery", 60, 1), "delivery salad": ("delivery", 40, 1),
    "the diner on Liberty Avenue": ("out", 60, 3), "the ramen place": ("out", 60, 2), "the taco place": ("out", 60, 2),
}
PRICES = {"delivery": "about $18", "out": "about $15", "grocery": "about $45"}  # shown, not tracked (pilot)
# What each brought (README 7.8 item plus food): only the owner eats or drinks it; tap water is unlimited.
BROUGHT = {"Claire": {"coffee": 10, "crackers": 4}, "Ethan": {"instant noodles": 2, "granola bar": 4},
           "Megan": {"peanut butter toast": 4, "tea": 10}, "Owen": {"pasta with jar sauce": 4}}
ITEM = {"Claire": "a coffee maker", "Ethan": "a vacuum", "Megan": "a kettle and a toaster", "Owen": "pots and pans"}
GROCERY = {"servings": 6, "fruit": 4}  # one trip: generic home-cooked servings plus snacks, owned by the buyer
KNOWN_RECIPES = {"Owen": {"pasta", "stir-fry", "chili", "omelet"}, "Megan": {"pasta", "stir-fry", "omelet", "salad"},
                 "Ethan": {"grilled cheese", "instant noodles"}, "Claire": {"salad", "grilled cheese"}}
# Quality (good, okay, bad) drawn once per (dish, source); each eater's verdict equals it with p 0.75, else one step.
TASTE_ROWS = {"bought": (0.50, 0.40, 0.10), "known_cook": (0.70, 0.25, 0.05), "known": (0.45, 0.45, 0.10),
              "new_cook": (0.50, 0.35, 0.15), "new": (0.30, 0.40, 0.30)}
TASTE_LINES = {"good": "To you it tastes really good.", "okay": "To you it's fine, nothing special.",
               "bad": "To you it tastes bland and off; you don't like it."}
DRINKS = {"water": {"thirst": -45, "fluid": 30}, "tea": {"thirst": -35, "fluid": 25, "energy": 5},
          "coffee": {"thirst": -25, "fluid": 25, "energy": 15}}
MEAL_FLUID, MEAL_THIRST = 10, -10
FULL_MEAL, FULL_AFTER = 60, 10   # a meal this filling leaves hunger at FULL_AFTER at most (user review, 2026-10-11)

# Body dynamics per 30-minute tick (DESIGN.md, revised by the design review).
HUNGER = {"awake": 5, "asleep": 0.5}
THIRST = {"awake": 5, "asleep": 1.5}
BLADDER = {"awake": 4, "asleep": 2.0}
ENERGY = {"active": -1.5, "rest": -1.0, "hard": -2.0, "needy": -2.0, "nap": 5, "coffee_crash": -5}
# Exercise: ticks, active ticks (the last ones), extras per active tick (hunger, thirst, energy), place.
EXERCISE = {"go for a run": (2, 2, (8, 15, -6), "out"), "do a home workout": (1, 1, (4, 8, -4), "room"),
            "go to the climbing gym": (4, 2, (6, 10, -5), "out")}
MOOD_RELAX, EXERCISE_MOOD, EXERCISE_MOOD_CAP, REPORT_SCALE, REPORT_CAP = 0.10, 4, 8, 3, 10
TASTE_MOOD = {"good": 4, "okay": 0, "bad": -4}
# Day-1 arrival state (hunger, thirst, bladder, energy), last meal, mood 45 for all.
ARRIVAL_STATE = {n: ((20, 20, 20, 80), "breakfast", "08:30") for n in ("Claire", "Ethan", "Megan", "Owen")}
UNPACK_TICKS, HELP_UNPACK = 0, 2   # couple pilot: moved in four weeks ago, nothing left to unpack
# Facts everyone sees on day 1 (scene, not instructions).
MOVE_IN_FACTS = ("The apartment comes with a stove, an oven, a microwave, a fridge, one pot and one pan. The wifi "
                 "router is still in its box with the password card taped to it, the fridge shelves are empty and "
                 "unassigned, there is no dish soap or paper towels yet, and a sign by the door says trash pickup "
                 "is Tuesday.")

PAIRS = {"ethan_claire": ("Ethan", "Claire"), "owen_megan": ("Owen", "Megan")}
ARRIVAL = {"Claire": "09:00", "Ethan": "09:00", "Megan": "09:00", "Owen": "09:00"}  # couple pilot: both at home at the start
# What each wrote in the roommate-finder chat before move-in (adapted from README 7.8 to two people).
CHAT = {"ethan_claire": [("Claire", "Hi, Claire here. Arriving Saturday around 10am. I'm bringing a coffee maker."),
                         ("Ethan", "Hey, Ethan. I'll get there around noon. I have a vacuum we can share."),
                         ("Claire", "Great, see you Saturday.")],
        "owen_megan": [("Megan", "Hi, Megan here! I'll get there early afternoon Saturday. I have a toaster and a kettle."),
                       ("Owen", "Owen here. Getting in around 3pm, I can bring pots and pans. Keys are in the lockbox, "
                                "the code is in the landlord's email."),
                       ("Megan", "Thanks, see you Saturday!")]}
# Day-2 family contact: fixed template text. Only Ethan's carries pressure (cast table).
FAMILY = {  # (time, kind, who, opening text)
    "Claire": ("10:00", "text", "your mom", "Your mom texts: \"How's the new place? Send pics when you're settled!\""),
    "Megan": ("11:00", "call", "your mom", "Your mom calls to hear how the move went. She asks about the apartment and your job, "
                               "and says everyone misses you."),
    "Owen": ("11:00", "text", "your brother", "Your brother texts: \"Season opener is Sunday the 13th. Found a spot to watch the Steelers yet?\""),
    "Ethan": ("19:00", "call", "your mom and dad", "Your mom calls. After asking about the move she says: \"So, have you met anyone nice "
                               "yet? Your cousin's engagement party is next month, everyone will ask.\" Your dad adds "
                               "that you're not getting any younger."),
}
# ---------- v2: time (the town's 10 game seconds per step) and four days
STEP = 10                   # game seconds per step (Generative Agents sec_per_step)
TICK = 1800                 # v1's tick, the unit of the per-tick rates and tick counts above
DAYS = (1, 2, 3)   # couple pilot: a weekend and a work day, four weeks after move-in
DAY_NAME = {1: "Saturday, October 3", 2: "Sunday, October 4", 3: "Monday, October 5",
            4: "Tuesday, October 6"}  # day 4: only the small hours after the last day
DAY_SHORT = {1: "Sat", 2: "Sun", 3: "Mon", 4: "Tue"}
# Work and weekly routine, from README 5.2 (shown in the persona; the fixed items below put it on the calendar).
SCHEDULE_TEXT = {
    "Ethan": "Your work week: Monday to Friday 8:00-17:00, at the office except Tuesdays and Thursdays, when you work "
             "from home in your room.",
    "Owen": "Your work week: three 12-hour day shifts (7:00-19:30); you leave at 6:30 and get home around 20:00. This "
            "week your shifts are Monday, Wednesday and Friday.",
    "Megan": "Your work week: fully remote, Monday to Friday 9:00-17:30, from your room.",
    "Claire": "Your work week: Monday to Friday 7:15-15:30 at school (you leave at 6:45 and are back around 16:00); you "
              "grade papers most weeknights at home.",
}
# Fixed obligations per day: (start, end, what, place). The program starts them; breaking one is logged.
# Monday Sep 7 is Labor Day (README 7.7). Owen's real rota is generated in M0; the pilot assumes his first shift
# is Tuesday. Working from home leaves the midday hour free (README 5.2).
FIXED = {  # couple pilot: Sunday errands and prep, then Monday at work (Ethan is at the office on Mondays)
    2: {"Owen": [("10:00", "11:00", "pick up your work scrubs from the laundromat", "out")],
        "Megan": [("13:00", "15:00", "finish a report for Monday's team meeting", "room")],
        "Claire": [("14:00", "16:00", "plan this week's lessons", "room")],
        "Ethan": [("15:00", "18:00", "catch up on work email", "room")]},
    3: {"Owen": [("06:30", "20:00", "work a 12-hour shift at the hospital", "out")],
        "Claire": [("06:45", "16:00", "teach at school", "out")],
        "Ethan": [("07:30", "17:30", "work at the office", "out")],
        "Megan": [("09:00", "12:00", "work", "room"), ("13:00", "17:30", "work", "room")]},
}
WORK_LUNCH = "12:00"        # someone at work during this time eats lunch there (program care while out)
# Sleep (user, 2026-10-10): no set bedtime; people sleep when sleepy and set their own alarms. Sleep pressure is
# hours-equivalent: +1 per hour awake, -SP_RECOVER per hour asleep (so 7.5 h clear 15 h awake), plus a daily
# rhythm, sleepiest at CIRC_PEAK (two-process model of sleep regulation). Felt sleepiness = pressure + rhythm.
DAY1_START, DAY1_WOKE, BEDTIME = "09:00", "08:00", "23:30"   # BEDTIME: only the plan horizon and the late-bed term
SP_RECOVER, CIRC_AMP, CIRC_PEAK = 2.0, 3.0, 4.0
SLEEPY = [(12, "a bit sleepy"), (15, "sleepy"), (17, "very sleepy")]   # felt sleepiness -> words (none below 12)
CAN_SLEEP, FALL_ASLEEP = 12, 20      # sleep is offered from "a bit sleepy" (or when tired); asleep anyway at 20
SLEEP_GAP = 3 * 3600                 # at least this long awake between two sleeps
NAP_MAX = 2 * 3600                   # a nap ends on its own after at most this long, so it cannot replace the night
NIGHT_FROM, NIGHT_TO = "20:00", "06:00"   # a sleep starting in this window is the night's sleep
SLEEP_NEED = (7.0, 8.0)              # hours of night sleep when waking on one's own; one draw per person and run
SHORT_SLEEP_ENERGY = 10              # morning energy lost per hour slept under the need (woken by an alarm)
LAST_NIGHT_CAP = "06:00"             # after the last day, anyone still up goes to bed at this time
# Conversation timing (the user's choice: the model estimates both). Speech reference: about 170 words per
# minute in American English conversation (LDC telephone corpus); model values are clamped around it.
SPEECH_WPS = 170 / 60
TAKES_BOUNDS = (0.5, 2.0)   # times the word-count speaking time
PAUSE_MAX, REPLY_MAX_MIN = 60, 240
CAP_TALK = 30               # lines per conversation, a bound only (conversations end by CONTINUE: no)
# Prompting (seconds). Presence changes wake at most once per refractory period; direct messages always wake.
PRESENCE_REFRACTORY, DECISION_GAP, IDLE_REPROMPT, NEED_REPEAT, JOINT_TALK_GAP = 600, 300, 600, 3600, 1800
REPLAN_GAP, INVITE_EXPIRY, DELIVERY, CALL_LEN = 3600, 3600, 1800, 900
FLUID_DELAYS, COFFEE_CRASH = (3600, 5400), 3600   # a drink reaches the bladder 1-1.5 h later (C08)
# Memory (README 8 and the paper's retrieval; reflection threshold from the paper).
RETRIEVE_K, RETRIEVE_RECENT, RETRIEVE_MAX_REFL, RECENCY_DECAY, REFLECT_AT = 12, 6, 3, 0.995, 150
DECOMPOSE_MIN = 3600        # activities at least this long are broken into 5-minute-grain steps (town)
BGE_M3 = ("/scratch/bbmr/zwang60/HeatAtt_Herz/hf-home/hub/models--BAAI--bge-m3/snapshots/"
          "5617a9f61b028005a4858fdac845db406aefb181")

# ---------- couple pilot (user, 2026-10-10): the two became a couple two weeks before the start. The history is the
# same program-written fact for both; each relationship step needs both people (README 7.6).
COUPLE_SINCE = "Monday, September 21"
STOCKED = {"servings": 4, "fruit": 2}   # four weeks in: some groceries of one's own, besides what each brought
SHARED = {"ethan_claire": ("playing board games at the kitchen table", "the taco place"),
          "owen_megan": ("cooking new recipes together", "the ramen place")}
HISTORY = ("On Saturday, September 5, you and {o} moved in as strangers who had found each other on a roommate-finder "
           "app. In the first weeks you got to know each other, mostly by {hobby} in the evenings. On Saturday, "
           "September 19, the two of you went to {place}, and it felt like a date. On Monday, September 21, you and {o} "
           "agreed to be a couple. Since then you have spent most evenings together, though each of you still sleeps "
           "in your own room. You have not had a real argument yet.")
# Shown in every prompt while they are a couple: caring about the other and about oneself (user: both are needed
# for real friction; it also counters the model's default of always giving in, README 16.2).
TOGETHER = ("You and {o} have been a couple since {since}. You are into {o}, you care about them and want this to work. "
            "You also have your own needs, plans and limits, and you do not always put {o} first.")
# Round 2 (user, 2026-10-11): each person's romance paragraph rewritten for life in a relationship, from the same
# traits as the single-life ROMANCE paragraphs (how they show it, what they need, what they do when hurt). Differences
# come from the people as written, not from rules about gender.
COUPLE_ROMANCE = {
    "Ethan": "Being with {o} matters to you more than you show. You show it by doing things for her: fixing what is "
             "broken, remembering what she likes, planning something for the two of you. Saying sweet things out loud is "
             "hard for you; your compliments come out stiff, and you often miss hints until much later. You like to know "
             "where things stand, and it bothers you when plans change at the last minute or a text goes unanswered. "
             "When you are hurt you go quiet and think it over on your own before you say anything.",
    "Claire": "With {o}, you want things to stay fun. You like playful teasing, a little spontaneity, and {o} making the "
              "first move; too much planning or politeness makes it feel like you are just roommates again, and you get "
              "restless. You are not sure yet how serious this is, and talk about the future makes you uneasy. When "
              "something bothers you, you say it lightly or with a joke, and you get sharp if it keeps happening.",
    "Owen": "Flirting and teasing come easily to you, and you like to keep things light and fun with {o}. You are not "
            "thinking about the long term yet, and you are honest with yourself about that. You need time for your own "
            "things, like climbing, games and calls with friends back home, and you feel crowded when every evening is "
            "planned around the two of you. When something bothers you, you brush it off with a joke and hope it passes.",
    "Megan": "You want this to be a real relationship, not a fling. Steady, sincere attention means more to you than "
             "smooth words, and you notice when {o}'s attention drifts or when he jokes his way out of a serious moment. "
             "You need to feel that you come first sometimes. When you are hurt you say so, calmly but clearly, and you "
             "want {o} to take it seriously.",
}
# Round 2 (user, 2026-10-11: "they talk like they barely know each other"): the same couple facts for both, each
# from their own side, so the model has a register for two people who are close. Places and things are ones they
# already share; no new people or places.
INTIMACY = {
    "Ethan": "How the two of you are together: you are relaxed with each other now. Claire calls you \"planner\" to tease "
             "you about your color-coded calendar, and you have started calling her \"trouble\" when she drags you off "
             "your schedule. You ask each other for things straight out and skip the polite thank-yous for small stuff. "
             "Last night she fell asleep on your shoulder halfway through a movie, and last Sunday the two of you stayed "
             "up past midnight over a board game she still says you cheated at.",
    "Claire": "How the two of you are together: you are relaxed with each other now. Ethan's color-coded calendar is your "
              "favorite thing to tease him about, and you call him \"planner\"; lately he calls you \"trouble\" when you "
              "drag him off his schedule, which you secretly like. You ask each other for things straight out and skip "
              "the polite thank-yous for small stuff. Last night you fell asleep on his shoulder halfway through a movie, "
              "and last Sunday the two of you stayed up past midnight over a board game you still say he cheated at.",
    "Owen": "How the two of you are together: you are relaxed with each other now. You call Megan \"chef\" since her "
            "omelet beat yours, and she calls you \"trouble\". You ask each other for things straight out and skip the "
            "polite thank-yous for small stuff. Last Sunday she spent the whole afternoon in your room with her head on "
            "your shoulder while you watched football, and the two of you keep a running argument about whose turn it "
            "is to do the dishes.",
    "Megan": "How the two of you are together: you are relaxed with each other now. Owen has called you \"chef\" since "
             "your omelet beat his, and you call him \"trouble\". You ask each other for things straight out and skip the "
             "polite thank-yous for small stuff. Last Sunday you spent the whole afternoon in his room with your head on "
             "his shoulder while he watched football, and the two of you keep a running argument about whose turn it is "
             "to do the dishes.",
}
LATELY_HOURS = 24      # how long a small thing that happened with the partner stays in the prompt
LATELY_SHOWN = 3       # the most recent ones shown
FAMILY = {  # day 2 contact, adapted to four weeks in; Ethan's still carries the pressure (cast table)
    "Claire": ("10:00", "text", "your mom", "Your mom texts: \"How are things? You haven't called in a while!\""),
    "Megan": ("11:00", "call", "your mom", "Your mom calls to catch up. She asks about your job and the apartment, and "
                               "says everyone misses you."),
    "Owen": ("11:00", "text", "your brother", "Your brother texts: \"Steelers play tonight. You watching?\""),
    "Ethan": ("19:00", "call", "your mom and dad", "Your mom calls. After asking about work she says: \"So, have you met anyone nice "
                               "yet? Your cousin's engagement party is next month, everyone will ask.\" Your dad adds "
                               "that you're not getting any younger."),
}
