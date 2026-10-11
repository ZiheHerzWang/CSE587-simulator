"""Read-only replay of a run from its llm_calls.jsonl (never writes the log): the events so far. Works for v1 and
v2 alike (v2 logs its embedding vectors as calls too); the caller puts the right sim package on sys.path."""
import hashlib
import json

digest = lambda t: hashlib.sha256(t.encode()).hexdigest()[:16]


def replay(log_path, sim):
    log = []
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                log.append(json.loads(line))
            except json.JSONDecodeError:
                break
    gen, n = sim.run(), 0
    reqs = next(gen)
    try:
        while n + len(reqs) <= len(log):
            recs = log[n:n + len(reqs)]
            assert all(r["prompt_sha"] == digest(q["prompt"]) for q, r in zip(reqs, recs)), log_path
            n += len(reqs)
            reqs = gen.send([r["output"] for r in recs])
    except StopIteration:
        pass
    return sim, n, len(log)
