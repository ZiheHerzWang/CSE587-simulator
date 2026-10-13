"""Fixed world for the duo town version (user, 2026-10-11): characters, personas, the body as feelings, time and
memory constants, and the two scenarios. Smallville facts: ../duo_pilot/v2_design/town_research.json."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mbti_pilot"))
from run_pilot import SHELLS  # noqa: E402  (README 5.2 shell facts, one source)

PARAGRAPHS = json.loads((HERE.parent / "mbti_pilot" / "paragraphs.json").read_text())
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

KNOWN_RECIPES = {"Owen": {"pasta", "stir-fry", "chili", "omelet"}, "Megan": {"pasta", "stir-fry", "omelet", "salad"},
                 "Ethan": {"grilled cheese", "instant noodles"}, "Claire": {"salad", "grilled cheese"}}
ITEM = {"Claire": "a coffee maker", "Ethan": "a vacuum", "Megan": "a kettle and a toaster", "Owen": "pots and pans"}
PAIRS = {"ethan_claire": ("Ethan", "Claire"), "owen_megan": ("Owen", "Megan")}

# ---------- the body as feelings (user, 2026-10-11: numbers kept as feelings, never rules). Per 30-minute tick.
HUNGER = {"awake": 5, "asleep": 0.5}
THIRST = {"awake": 5, "asleep": 1.5}
BLADDER = {"awake": 4, "asleep": 2.0}
# Energy per tick by the type a character gives its own action; sleep restores it through the night's sleep quality.
ENERGY = {"other": -1.0, "work": -1.5, "exercise": -5.0, "eat": -1.0, "snack": -1.0, "drink": -1.0, "bathroom": -1.0,
           "nap": 5.0, "needy": -2.0}
SATIETY = {"eat": 60, "snack": 20}   # a whole action of this type; a full meal leaves hunger at FULL_AFTER at most
FULL_AFTER = 10
DRINK = {"thirst": -45, "fluid": 30}  # a drink action; a meal adds MEAL_FLUID and MEAL_THIRST
MEAL_FLUID, MEAL_THIRST = 10, -10
COFFEE_ENERGY, COFFEE_LATE = 15, "15:00"   # a drink whose words say coffee
EXERCISE_EXTRA = {"hunger": 4, "thirst": 8}   # per tick of exercise, on top of the awake rates
EXERCISE_MOOD, EXERCISE_MOOD_CAP = 4, 8   # per tick of exercise, applied when it ends
MOOD_RELAX, REPORT_SCALE, REPORT_CAP = 0.10, 3, 10
FLUID_DELAYS = (3600, 5400)   # a drink reaches the bladder 1-1.5 h later
TYPES = ("eat", "snack", "drink", "bathroom", "sleep", "nap", "exercise", "work", "other")
# Feelings that, when they reach a level, are perceived like an event (the character may react; nothing is forced).
FEELING_LEVELS = [("hunger", 55, "You notice you are getting hungry."), ("hunger", 75, "You are very hungry now."),
                  ("thirst", 60, "You notice you are thirsty."), ("bladder", 70, "You need to use the bathroom."),
                  ("bladder", 90, "You urgently need the bathroom."), ("energy", 25, "You feel exhausted."),
                  ("sleepiness", 15, "You are getting sleepy."), ("sleepiness", 17, "You are very sleepy.")]

# ---------- time, sleep, speech, memory
STEP = 10                   # game seconds per step (Smallville sec_per_step)
TICK = 1800                 # the unit of the per-tick body rates above
SP_RECOVER, CIRC_AMP, CIRC_PEAK = 2.0, 3.0, 4.0   # sleep pressure and daily rhythm (two-process model)
SLEEPY = [(12, "a bit sleepy"), (15, "sleepy"), (17, "very sleepy")]
NIGHT_FROM, NIGHT_TO = "20:00", "06:00"   # a sleep starting in this window is the night's sleep
SLEEP_NEED = (7.0, 8.0)
LAST_NIGHT_CAP = "06:00"             # after the last day, anyone still up goes to bed (run end only)
SPEECH_WPS, TAKES_BOUNDS, PAUSE_MAX, REPLY_MAX_MIN = 170 / 60, (0.5, 2.0), 60, 240
CAP_TALK = 16               # Smallville: at most 8 rounds, 16 utterances
RETENTION = 5               # Smallville: an event already among one's newest few is not perceived again
REVISE_GAP = 1800           # the rest of the day is revised after a reaction at most every half hour
DECOMPOSE_MIN = 3600        # Smallville decomposes blocks of an hour or more into 5-15 minute steps
CALL_LEN = 900
RETRIEVE_K, RETRIEVE_RECENT, RETRIEVE_MAX_REFL, RECENCY_DECAY, REFLECT_AT = 12, 6, 3, 0.995, 150
BGE_M3 = ("/scratch/bbmr/zwang60/HeatAtt_Herz/hf-home/hub/models--BAAI--bge-m3/snapshots/"
          "5617a9f61b028005a4858fdac845db406aefb181")
BEDTIME = "23:30"           # only the late-bed term of sleep quality
SHORT_SLEEP_ENERGY = 10     # morning energy lost per hour slept under the need (woken by an alarm)

# ---------- strangers: v2's move-in
MOVE_IN_FACTS = ("The apartment comes with a stove, an oven, a microwave, a fridge, one pot and one pan. The wifi "
                 "router is still in its box with the password card taped to it, the fridge shelves are empty and "
                 "unassigned, there is no dish soap or paper towels yet, and a sign by the door says trash pickup "
                 "is Tuesday.")
CHAT = {"ethan_claire": [("Claire", "Hi, Claire here. Arriving Saturday around 10am. I'm bringing a coffee maker."),
                         ("Ethan", "Hey, Ethan. I'll get there around noon. I have a vacuum we can share."),
                         ("Claire", "Great, see you Saturday.")],
        "owen_megan": [("Megan", "Hi, Megan here! I'll get there early afternoon Saturday. I have a toaster and a kettle."),
                       ("Owen", "Owen here. Getting in around 3pm, I can bring pots and pans. Keys are in the lockbox, "
                                "the code is in the landlord's email."),
                       ("Megan", "Thanks, see you Saturday!")]}
SCHEDULE_STRANGERS = {
    "Ethan": "Your work week: Monday to Friday 8:00-17:00, at the office except Tuesdays and Thursdays, when you work "
             "from home in your room.",
    "Owen": "Your work week: three 12-hour day shifts (7:00-19:30); you leave at 6:30 and get home around 20:00. This "
            "week your first shift is Tuesday.",
    "Megan": "Your work week: fully remote, Monday to Friday 9:00-17:30, from your room.",
    "Claire": "Your work week: Monday to Friday 7:15-15:30 at school (you leave at 6:45 and are back around 16:00); you "
              "grade papers most weeknights at home.",
}
# Round 2 (2026-10-11): usual sleep times, one line per shell by job (round 1: bedtimes 20-23 h and natural waking at
# 4-5 am, written into plans before any sleepiness). Information only; nothing enforces them.
SLEEP_HABIT = {
    "Ethan": "On work nights you usually go to bed around 23:00 and get up at 6:30; on weekends you stay up until about "
             "midnight and get up around 8:30.",
    "Owen": "Before a shift you go to bed around 22:00 and get up at 5:30; on days off you stay up past midnight and "
            "sleep in until about 9:00.",
    "Megan": "On work nights you usually go to bed around 23:30 and get up around 7:30; on weekends you stay up until "
             "about 00:30 and get up around 9:00.",
    "Claire": "On school nights you usually go to bed around 22:30 and get up at 5:45; on weekends you stay up until "
              "about 1:00 and sleep in until around 9:30.",
}
FIXED_STRANGERS = {
    2: {"Owen": [("10:00", "11:00", "run an errand for the hospital ID badge", "out")],
        "Megan": [("13:00", "15:00", "set up your desk and work laptop for Tuesday", "room")],
        "Claire": [("14:00", "16:00", "plan this week's lessons", "room")],
        "Ethan": [("15:00", "18:00", "catch up on work email", "room")]},
    4: {"Owen": [("06:30", "20:00", "work a 12-hour shift at the hospital", "out")],
        "Claire": [("06:45", "16:00", "teach at school", "out")],
        "Ethan": [("08:00", "12:00", "work from home", "room"), ("13:00", "17:00", "work from home", "room")],
        "Megan": [("09:00", "12:00", "work", "room"), ("13:00", "17:30", "work", "room")]},
}
FAMILY_STRANGERS = {  # (time, kind, who, opening text)
    "Claire": ("10:00", "text", "your mom", "Your mom texts: \"How's the new place? Send pics when you're settled!\""),
    "Megan": ("11:00", "call", "your mom", "Your mom calls to hear how the move went. She asks about the apartment and your job, "
                               "and says everyone misses you."),
    "Owen": ("11:00", "text", "your brother", "Your brother texts: \"Season opener is Sunday the 13th. Found a spot to watch the Steelers yet?\""),
    "Ethan": ("19:00", "call", "your mom and dad", "Your mom calls. After asking about the move she says: \"So, have you met anyone nice "
                               "yet? Your cousin's engagement party is next month, everyone will ask.\" Your dad adds "
                               "that you're not getting any younger."),
}

# ---------- couple: the couple pilot's start (Sat Oct 3 - Mon Oct 5)
# ---------- couple pilot (user, 2026-10-10): the two became a couple two weeks before the start. The history is the
# same program-written fact for both; each relationship step needs both people (README 7.6).
COUPLE_SINCE = "Monday, September 21"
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

FIXED_COUPLE = {  # couple pilot: Sunday errands and prep, then Monday at work (Ethan is at the office on Mondays)
    2: {"Owen": [("10:00", "11:00", "pick up your work scrubs from the laundromat", "out")],
        "Megan": [("13:00", "15:00", "finish a report for Monday's team meeting", "room")],
        "Claire": [("14:00", "16:00", "plan this week's lessons", "room")],
        "Ethan": [("15:00", "18:00", "catch up on work email", "room")]},
    3: {"Owen": [("06:30", "20:00", "work a 12-hour shift at the hospital", "out")],
        "Claire": [("06:45", "16:00", "teach at school", "out")],
        "Ethan": [("07:30", "17:30", "work at the office", "out")],
        "Megan": [("09:00", "12:00", "work", "room"), ("13:00", "17:30", "work", "room")]},
}
FAMILY_COUPLE = {  # day 2 contact, adapted to four weeks in; Ethan's still carries the pressure (cast table)
    "Claire": ("10:00", "text", "your mom", "Your mom texts: \"How are things? You haven't called in a while!\""),
    "Megan": ("11:00", "call", "your mom", "Your mom calls to catch up. She asks about your job and the apartment, and "
                               "says everyone misses you."),
    "Owen": ("11:00", "text", "your brother", "Your brother texts: \"Steelers play tonight. You watching?\""),
    "Ethan": ("19:00", "call", "your mom and dad", "Your mom calls. After asking about work she says: \"So, have you met anyone nice "
                               "yet? Your cousin's engagement party is next month, everyone will ask.\" Your dad adds "
                               "that you're not getting any younger."),
}

SCENARIOS = {
    "strangers": dict(days=(1, 2, 3, 4), start="09:00", woke="07:00", unpacked=False,
                      day_name={1: "Saturday, September 5", 2: "Sunday, September 6",
                                3: "Monday, September 7 (Labor Day, a holiday)", 4: "Tuesday, September 8",
                                5: "Wednesday, September 9"},
                      day_short={1: "Sat", 2: "Sun", 3: "Mon", 4: "Tue", 5: "Wed"},
                      arrival={"Claire": "10:00", "Ethan": "12:00", "Megan": "13:30", "Owen": "15:00"},
                      arrival_state={"Claire": ((15, 20, 30, 80), "breakfast", "08:00"),
                                     "Ethan": ((35, 30, 35, 78), "breakfast", "08:00"),
                                     "Megan": ((25, 30, 40, 76), "lunch on the way", "12:30"),
                                     "Owen": ((30, 35, 40, 72), "lunch before leaving", "13:00")},
                      schedule=SCHEDULE_STRANGERS, fixed=FIXED_STRANGERS, family=FAMILY_STRANGERS),
    "couple": dict(days=(1, 2, 3), start="09:00", woke="08:00", unpacked=True,
                   day_name={1: "Saturday, October 3", 2: "Sunday, October 4", 3: "Monday, October 5",
                             4: "Tuesday, October 6"},
                   day_short={1: "Sat", 2: "Sun", 3: "Mon", 4: "Tue"},
                   arrival={n: "09:00" for n in ("Claire", "Ethan", "Megan", "Owen")},
                   arrival_state={n: ((20, 20, 20, 80), "breakfast", "08:30") for n in ("Claire", "Ethan", "Megan", "Owen")},
                   schedule={n: t.replace("week your first shift is Tuesday.", "week your shifts are Monday, Wednesday and Friday.")
                             for n, t in SCHEDULE_STRANGERS.items()},
                   fixed=FIXED_COUPLE, family=FAMILY_COUPLE),
}
