"""A deterministic stand-in for the model, for tests: well-formed replies chosen by a hash of the prompt."""
import hashlib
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
        options = acts[action].split(" | ")
        detail = re.sub(r"HH:MM \([^)]*\)", "20:00", r.choice(options))
        quick = re.findall(r"^- (.+)$", prompt.split("(ALSO):")[1].split("You may also send")[0], re.M)
        also = r.choice(quick + ["none"] * 3)
        say = r.choice(["", "", "Hey, how's it going?", "Do you know the wifi password?"])
        return f"THOUGHT: I should {action}.\nACTION: {action}\nDETAIL: {detail}\nSAY: {say}\nALSO: {also}\nMESSAGE: none"
    if kind == "turn":
        accept = f"\nACCEPT: {r.choice(['yes', 'no'])}" if "ACCEPT:" in prompt else ""
        say = r.choice(["Sure.", "Yeah, I just got here.", "", "Nice to meet you.", "I'm going to unpack."])
        return f"INNER: They seem fine.\nSAY: {say}{accept}\nCONTINUE: {r.choice(['yes', 'yes', 'no'])}"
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
    if kind == "reflection":
        return "Long day.\nABOUT X: seems okay.\nPLAN: sleep in."
    if kind == "survey":
        keys = re.findall(r"^(liking|romantic|trust|comfort|mood): ", prompt, re.M)
        return "\n".join(f"{k}: {r.randint(3, 6)}" for k in keys) + "\nimpression: Seems nice enough."
    raise ValueError(kind)


def kind_of(prompt):
    """The request kind, read back from a prompt (for driving through driver.drive, which passes prompts only).
    Each pattern comes from a task template, not from text that can also appear in the history."""
    for pattern, kind in (("STYLE: <one word", "style"), ("TRUST: <1-7>", "rating_trust"),
                          ("ROMANTIC: <1-7>\nMOOD: <-2 to +2>", "closing"), ("ACTION: <one action", "decision"),
                          ("CONTINUE: <yes", "turn"), ("Reply in this format:\nLIKING: <1-7>", "rating"),
                          ("You are on the phone with", "call_turn"), ("just ended.\nMOOD:", "call_closing"),
                          ("private questionnaire", "survey"), ("Then one line that starts with ABOUT", "reflection")):
        if pattern in prompt:
            return kind
    raise ValueError(prompt[-300:])


def generate(prompts, max_new_tokens):
    return [stub(p, kind_of(p)) for p in prompts]


def run_stub(gen, fail_every=0):
    """Drive a simulation generator with stub replies; fail_every=n returns garbage for every n-th call."""
    n, reqs = 0, next(gen)
    try:
        while True:
            outs = []
            for req in reqs:
                n += 1
                outs.append("garbage" if fail_every and n % fail_every == 0 else stub(req["prompt"], req["kind"]))
            reqs = gen.send(outs)
    except StopIteration as stop:
        return stop.value, n
