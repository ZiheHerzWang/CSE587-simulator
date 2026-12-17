"""One character's memory stream (Generative Agents, Park et al. 2023, section 4; README 8).

Nodes are program state. Their text is written by the program from templates (observations, seeds, plans), or is the
character's own words (thoughts, its own view of a conversation, reflections). Importance comes from the character's
model (1-10) and the embedding from bge-m3; both arrive later through Sim.prepare(), so a node can exist briefly
without them.

Retrieval follows the paper, not the released code: recency 0.995 per game hour since the node was last retrieved,
importance and relevance, each min-max normalized over the candidates and summed with equal weights. (The released
code weights them 0.5/3/2 and ranks recency so that the oldest node scores highest.) README 8 adds: the most recent
observations are always shown, and at most 3 reflections are.
"""
import math

import world as W



class Memory:
    def __init__(self):
        self.nodes = []
        self.since_reflection = 0.0   # summed importance of new nodes since the last reflection (paper: 150)
        self.mark = 0                 # first node id after the last reflection

    def add(self, kind, text, s, importance=None, evidence=None):
        node = {"id": len(self.nodes), "kind": kind, "text": text, "s": s, "last": s, "importance": importance,
                "evidence": evidence or [], "vec": None}
        self.nodes.append(node)
        if importance is not None:
            self.count(node)
        return node

    def count(self, node):
        if node["kind"] not in ("plan", "reflection"):
            self.since_reflection += node["importance"]

    def unscored(self):
        return [n for n in self.nodes if n["importance"] is None]

    def unembedded(self):
        return [n for n in self.nodes if n["vec"] is None]

    def retrieve(self, qvec, now, k, recent, max_refl, exclude=(), touch=True):
        """Top-k nodes for a query vector, returned in time order. touch=False leaves last-access times alone, so
        measurement calls (ratings, surveys) do not change what the character later remembers."""
        cands = [n for n in self.nodes if n["id"] not in exclude and n["vec"] is not None and n["importance"] is not None]
        if not cands:
            return []
        rec = [W.RECENCY_DECAY ** ((now - n["last"]) / 3600) for n in cands]
        imp = [n["importance"] for n in cands]
        rel = [round(sum(a * b for a, b in zip(qvec, n["vec"])), 6) for n in cands]
        score = [a + b + c for a, b, c in zip(norm(rec), norm(imp), norm(rel))]
        order = sorted(range(len(cands)), key=lambda i: (-round(score[i], 9), cands[i]["id"]))
        picked = [cands[i] for i in sorted(range(len(cands)), key=lambda i: (-cands[i]["s"], -cands[i]["id"]))
                  if cands[i]["kind"] == "obs"][:recent]
        refl = sum(n["kind"] == "reflection" for n in picked)
        for i in order:
            if len(picked) >= k:
                break
            n = cands[i]
            if n in picked or n["kind"] == "reflection" and refl >= max_refl:
                continue
            picked.append(n)
            refl += n["kind"] == "reflection"
        if touch:
            for n in picked:
                n["last"] = now
        return sorted(picked, key=lambda n: (n["s"], n["id"]))


def norm(xs):
    lo, hi = min(xs), max(xs)
    return [0.5] * len(xs) if math.isclose(lo, hi) else [(x - lo) / (hi - lo) for x in xs]
