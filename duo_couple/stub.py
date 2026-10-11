"""A deterministic stand-in for the models, for tests: well-formed replies chosen by a hash of the prompt, and
bag-of-words vectors in place of bge-m3."""
import hashlib
import math
import random
import re


def stub(prompt, kind):
    r = random.Random(hashlib.sha256(prompt.encode()).hexdigest())
    if kind == "decision":
        menu = re.findall(r"^- ([a-z_]+): (.+)$", prompt.split("What do you do now?")[1].split("You may also")[0], re.M)
        hungry = "very hungry" in prompt or ", hungry" in prompt
        acts = dict(menu)
        prefer = ["eat", "cook", "order"] if hungry and any(a in acts for a in ("eat", "cook", "order")) else list(acts)
        action = r.choice([a for a in prefer if a in acts])
        detail = re.sub(r"HH:MM \([^)]*\)", "20:00", r.choice(acts[action].split(" | ")))
        quick = re.findall(r"^- (.+)$", prompt.split("(ALSO):")[1].split("You may also send")[0].split("Reply in")[0], re.M)
        also = r.choice(quick + ["none"] * 3)
        say = r.choice(["", "", "Hey, how's it going?", "Do you know the wifi password?"])
        return (f"THOUGHT: I should {action}.\nACTION: {action}\nDETAIL: {detail}\nSAY: {say}\n"
                f"TAKES: {r.choice([1, 2, 3])}\nALSO: {also}\nMESSAGE: none")
    if kind in ("turn", "opening", "text"):
        accept = f"\nACCEPT: {r.choice(['yes', 'no'])}" if "ACCEPT:" in prompt else ""
        say = r.choice(["Sure.", "Yeah, I just got here.", "", "Nice to meet you.", "I'm going to unpack."])
        timing = {"turn": f"PAUSE: {r.choice([0.3, 1, 4, 12])}\n", "opening": "", "text": ""}[kind]
        tail = f"\nREPLY_IN: {r.choice([0, 5, 30])}" if kind == "text" else f"\nTAKES: {r.choice([1, 2, 3])}"
        return f"INNER: They seem fine.\n{timing}SAY: {say}{tail}{accept}\nCONTINUE: {r.choice(['yes', 'yes', 'no'])}"
    if kind in ("rating", "rating_trust"):
        extra = f"\nTRUST: {r.randint(2, 6)}" if kind == "rating_trust" else ""
        return f"LIKING: {r.randint(3, 6)}\nROMANTIC: {r.randint(1, 4)}{extra}"
    if kind == "style":
        return f"STYLE: {r.choice(['warm', 'neutral', 'rude', 'flirtatious'])}"
    if kind == "closing":
        return f"INNER: That was okay.\nLIKING: {r.randint(3, 6)}\nROMANTIC: {r.randint(1, 4)}\nMOOD: {r.choice(['-1', '0', '+1'])}"
    if kind == "call_turn":
        return "INNER: Here we go again.\nSAY: I just moved in, Mom."
    if kind == "call_closing":
        return f"INNER: Glad that's over.\nMOOD: {r.choice(['-1', '0'])}"
    if kind == "plan":
        h, m = map(int, re.search(r"\b(\d{2}):(\d{2})\. You are", prompt).groups())
        acts = re.search(r"ACTIVITY is one of: (.+?)\.\n", prompt).group(1).split(", ")
        free = re.search(r"for free time, one of: (.+?); for exercise", prompt).group(1).split("; ")
        t, lines = h * 60 + m + 15, ["TODAY: Settle in and take it easy."]
        while t < 22 * 60 and len(lines) < 6:
            a, length = r.choice(acts), r.choice([30, 45, 60, 90])
            detail = r.choice(free) if a == "free time" else r.choice(["run", "home workout"]) if a == "exercise" else ""
            lines.append(f"{t // 60:02d}:{t % 60:02d}-{(t + length) // 60:02d}:{(t + length) % 60:02d} | {a} | {detail}")
            t += length + r.choice([0, 30, 60])
        return "\n".join(lines)
    if kind == "decompose":
        n = int(re.search(r"\((\d+) minutes\)", prompt).group(1))
        a = max(5, (n // 3) - (n // 3) % 5)
        return f"getting started (minutes: {a})\nworking through it (minutes: {a})\nwrapping up (minutes: {n - 2 * a})"
    if kind == "importance":
        return f"RATING: {r.randint(1, 8)}"
    if kind == "focal":
        return "Q1: How is living here going?\nQ2: What is my roommate like?\nQ3: What should I do tomorrow?"
    if kind == "insight":
        return "INSIGHT: Things are going fine so far (because of 0, 1)\nINSIGHT: My roommate seems okay (because of 1)"
    if kind == "nightly":
        name = re.search(r"starts with ABOUT ([A-Z]+):", prompt).group(1)
        first = re.search(r"Tomorrow you have: (\d{2}):(\d{2})", prompt)
        alarm = (f"{int(first.group(1)) - 1:02d}:{first.group(2)}" if first and r.random() < 0.8
                 else r.choice(["none", "none", "08:00"]))
        return f"Long day.\nABOUT {name}: seems okay.\nSTATUS: Settling into the new place.\nALARM: {alarm}"
    if kind == "survey":
        keys = re.findall(r"^(liking|romantic|trust|comfort|mood|satisfaction|annoyed): ", prompt, re.M)
        return "\n".join(f"{k}: {r.randint(3, 6)}" for k in keys) + "\nimpression: Seems nice enough."
    raise ValueError(kind)


def kind_of(prompt):
    """The request kind, read back from a prompt (for driving through driver.drive, which passes prompts only).
    Each pattern comes from a task template, not from text that can also appear in a memory."""
    for pattern, kind in (("STYLE: <one word", "style"), ("TRUST: <1-7>", "rating_trust"),
                          ("ROMANTIC: <1-7>\nMOOD: <-2 to +2>", "closing"), ("ACTION: <one action", "decision"),
                          ("REPLY_IN: <how many", "text"), ("PAUSE: <how many seconds", "turn"),
                          ("or stay quiet (leave SAY", "opening"), ("Reply in this format:\nLIKING: <1-7>", "rating"),
                          ("You are on the phone with", "call_turn"), ("just ended.\nMOOD:", "call_closing"),
                          ("private questionnaire", "survey"), ("starts with ALARM:", "nightly"),
                          ("HH:MM-HH:MM | ACTIVITY | DETAIL", "plan"), ("In 5-minute increments, list the steps", "decompose"),
                          ("rate how poignant the following is for you", "importance"),
                          ("most salient high-level questions", "focal"), ("high-level insights can you infer", "insight")):
        if pattern in prompt:
            return kind
    raise ValueError(prompt[-300:])


def embed(texts):
    """Hashed bag-of-words vectors (32 dims, unit length, 4 decimals) in place of bge-m3."""
    out = []
    for t in texts:
        v = [0.0] * 32
        for w in re.findall(r"[a-z']+", t.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 32] += 1
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        out.append([round(x / n, 4) for x in v])
    return out


def generate(prompts, max_new_tokens):
    return [stub(p, kind_of(p)) for p in prompts]


def run_stub(gen, fail_every=0):
    """Drive a simulation generator with stub replies; fail_every=n returns garbage for every n-th model call."""
    n, reqs = 0, next(gen)
    try:
        while True:
            outs = []
            for req in reqs:
                if req["kind"] == "embed":
                    outs.append(embed([req["prompt"]])[0])
                    continue
                n += 1
                outs.append("garbage" if fail_every and n % fail_every == 0 else stub(req["prompt"], req["kind"]))
            reqs = gen.send(outs)
    except StopIteration as stop:
        return stop.value, n
