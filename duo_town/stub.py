"""A deterministic stand-in for the models, for tests: well-formed replies chosen by a hash of the prompt, and
bag-of-words vectors in place of bge-m3."""
import hashlib
import math
import random
import re

PLACES = ["your room", "the kitchen/living room", "out: the grocery store", "out: the park"]
ACTS = [("scrolling on the phone", "other"), ("cooking pasta for dinner", "eat"), ("having a glass of water", "drink"),
        ("using the bathroom", "bathroom"), ("going for a run", "exercise"), ("eating a granola bar", "snack"),
        ("unpacking boxes", "other"), ("working on the laptop", "work"), ("taking a short nap", "nap")]


def line(r, t, length):
    what, kind = r.choice(ACTS)
    place = "your room" if kind in ("bathroom", "nap") else r.choice(PLACES)
    end = t + length
    return f"{t // 60 % 24:02d}:{t % 60:02d}-{end // 60 % 24:02d}:{end % 60:02d} | {place} | {what} | {kind}"


def stub(prompt, kind):
    r = random.Random(hashlib.sha256(prompt.encode()).hexdigest())
    if kind == "react":
        h, m = map(int, re.search(r"starting at (\d{2}):(\d{2});", prompt).groups())
        can = "- talk:" in prompt
        react = r.choice(["continue", "continue", "change"] + (["talk", "talk"] if can else []))
        say = r.choice(["Hey, how's it going?", "Did you eat yet?"]) if react == "talk" else r.choice(["", "", "Back soon."])
        now = line(r, h * 60 + m, r.choice([5, 15, 30, 60])) if react == "change" else ""
        who = re.search(r"send one text message to (\w+)", prompt).group(1)
        msg = r.choice(["none"] * 6 + [f"{who}, are you home later?"])
        return (f"THOUGHT: I could {react}.\nREACT: {react}\nSAY: {say}\nTAKES: {r.choice([1, 2, 3])}\nNOW: {now}\n"
                f"MESSAGE: {msg}")
    if kind == "compose":
        who = re.search(r"You can text (\w+)", prompt).group(1)
        return f"THOUGHT: Maybe.\nMESSAGE: {r.choice(['none', 'none', f'{who}, what are you up to?'])}"
    if kind in ("turn", "text"):
        say = r.choice(["Sure.", "Yeah, I just got here.", "", "Nice to meet you.", "I'm going to unpack."])
        if kind == "text":
            h, m = map(int, re.search(r"starting at (\d{2}):(\d{2});", prompt).groups())
            now = line(r, h * 60 + m, 20) if r.random() < 0.15 else ""
            return (f"INNER: Okay.\nSAY: {say}\nREPLY_IN: {r.choice([0, 5, 30])}\n"
                    f"CONTINUE: {r.choice(['yes', 'no'])}\nNOW: {now}")
        return (f"INNER: They seem fine.\nPAUSE: {r.choice([0.3, 1, 4, 12])}\nSAY: {say}\nTAKES: {r.choice([1, 2, 3])}\n"
                f"CONTINUE: {r.choice(['yes', 'yes', 'no'])}")
    if kind == "rating":
        return f"LIKING: {r.randint(3, 6)}\nROMANTIC: {r.randint(1, 4)}"
    if kind == "closing":
        return f"INNER: That was okay.\nLIKING: {r.randint(3, 6)}\nROMANTIC: {r.randint(1, 4)}\nMOOD: {r.choice(['-1', '0', '+1'])}"
    if kind == "call_turn":
        return "INNER: Here we go again.\nSAY: I'm fine, Mom."
    if kind == "call_closing":
        return f"INNER: Glad that's over.\nMOOD: {r.choice(['-1', '0'])}"
    if kind == "plan":
        h, m = map(int, re.search(r"schedule from now \((\d{2}):(\d{2})\)", prompt).groups())
        t, lines = h * 60 + m, ["TODAY: Settle in and take it easy."]
        while t < 22 * 60 + r.choice([0, 60, 120]) and len(lines) < 9:
            length = r.choice([15, 30, 60, 90])
            lines.append(line(r, t, length))
            t += length + r.choice([0, 0, 15])
        lines.append(f"{t // 60 % 24:02d}:{t % 60:02d}-07:00 | your room | sleeping | sleep")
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
        return f"Long day.\nABOUT {name}: seems okay.\nSTATUS: Settling in.\nALARM: {alarm}"
    if kind == "survey":
        keys = re.findall(r"^(liking|romantic|trust|comfort|mood|relation|satisfaction|annoyed): ", prompt, re.M)
        return "\n".join(f"{k}: {r.randint(2, 6)}" for k in keys) + "\nimpression: Seems nice enough."
    raise ValueError(kind)


def kind_of(prompt):
    """The request kind, read back from a prompt (for driving through driver.drive, which passes prompts only).
    Each pattern comes from a task template, not from text that can also appear in a memory."""
    for pattern, kind in (("REACT: <", "react"), ("You have your phone in your hands", "compose"), ("REPLY_IN: <how many", "text"), ("PAUSE: <how many seconds", "turn"),
                          ("ROMANTIC: <1-7>\nMOOD: <-2 to +2>", "closing"),
                          ("Reply in this format:\nLIKING: <1-7>", "rating"),
                          ("You are on the phone with", "call_turn"), ("just ended.\nMOOD:", "call_closing"),
                          ("private questionnaire", "survey"), ("starts with ALARM:", "nightly"),
                          ("Then write your schedule from now", "plan"),
                          ("In 5-minute increments, list the steps", "decompose"),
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
