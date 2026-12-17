"""Run several simulations in lockstep and batch their model calls.

A simulation is a generator that yields a list of requests ({"kind", "prompt", "max_new_tokens"}) and receives
the list of outputs in the same order. Every output is appended to that simulation's llm_calls.jsonl. On a
restart the logged outputs are replayed in order, so the simulation reaches exactly the same state and then
continues live; a prompt that differs from the logged one means the code changed, and the run stops. A line cut
off by a killed job, or a partial last batch, is dropped (printed to the job log) and regenerated (C39).
"""
import hashlib
import json

# README D6(c): the model card's non-thinking settings without presence penalty.
SAMPLING = {"do_sample": True, "temperature": 0.7, "top_p": 0.8, "top_k": 20}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


class Run:
    def __init__(self, name, gen, log_path):
        self.name, self.gen, self.log_path = name, gen, log_path
        self.cache = []
        lines = log_path.read_text().splitlines() if log_path.exists() else []
        for line in lines:
            try:
                self.cache.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut off when a job was killed: regenerate from here
                break
        if len(self.cache) < len(lines):
            print(f"[resume] {name}: dropped {len(lines) - len(self.cache)} unreadable line(s) at the end of the log",
                  flush=True)
            self._rewrite()
        self.n = 0                      # model calls answered so far
        self.result = None
        self.pending = self._step(None)

    def _step(self, outputs):
        try:
            return self.gen.send(outputs) if outputs is not None else next(self.gen)
        except StopIteration as stop:
            self.result = stop.value
            return None

    def replay(self):
        """Answer pending requests from the log while it has them; return the requests that need the model."""
        while self.pending and self.n + len(self.pending) <= len(self.cache):
            logged = self.cache[self.n:self.n + len(self.pending)]
            for req, rec in zip(self.pending, logged):
                if rec["prompt_sha"] != digest(req["prompt"]):
                    raise RuntimeError(f"{self.name}: call {rec['i']} prompt changed since it was logged; "
                                       "delete the run folder to start over")
            self.n += len(self.pending)
            self.pending = self._step([rec["output"] for rec in logged])
        if self.pending and self.n < len(self.cache):  # the job died inside a batch: drop the partial batch
            print(f"[resume] {self.name}: dropped {len(self.cache) - self.n} logged call(s) of a partial batch",
                  flush=True)
            self.cache = self.cache[:self.n]
            self._rewrite()
        return self.pending or []

    def _rewrite(self):
        self.log_path.write_text("".join(json.dumps(rec) + "\n" for rec in self.cache))

    def answer(self, outputs):
        with self.log_path.open("a") as f:
            for req, out in zip(self.pending, outputs):
                f.write(json.dumps({"i": self.n, "kind": req["kind"], "prompt_sha": digest(req["prompt"]),
                                    "prompt": req["prompt"], "output": out}) + "\n")
                self.n += 1
        self.pending = self._step(outputs)


def drive(runs, generate, batch, embed):
    """generate(prompts, max_new_tokens) -> texts; embed(texts) -> vectors. Steps every run until all have finished.
    Embedding requests (kind "embed") from all runs go to embed() together; the vectors are logged like texts, so a
    replay never recomputes them."""
    while True:
        live = [(run, req) for run in runs for req in run.replay()]
        if not live:
            return
        outputs = {}
        vecs = iter(embed([req["prompt"] for _, req in live if req["kind"] == "embed"]) if any(
            req["kind"] == "embed" for _, req in live) else [])
        texts = [(run, req) for run, req in live if req["kind"] != "embed"]
        done = {}
        for s in range(0, len(texts), batch):
            part = texts[s:s + batch]
            for (run, req), text in zip(part, generate([req["prompt"] for _, req in part],
                                                        max(req["max_new_tokens"] for _, req in part))):
                done[id(req)] = text
        for run, req in live:
            outputs.setdefault(id(run), []).append(done[id(req)] if req["kind"] != "embed" else next(vecs))
        for run in {id(r): r for r, _ in live}.values():
            run.answer(outputs[id(run)])


def hf_embed(path, device):
    """bge-m3 dense vectors: CLS pooling and L2 normalization (its 1_Pooling config), rounded to 4 decimals."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModel.from_pretrained(path, dtype=torch.float16).to(device).eval()

    def embed(texts):
        out = []
        for s in range(0, len(texts), 32):
            enc = tok(texts[s:s + 32], padding=True, truncation=True, max_length=1024, return_tensors="pt").to(device)
            with torch.inference_mode():
                v = torch.nn.functional.normalize(model(**enc).last_hidden_state[:, 0].float(), dim=-1)
            out += [[round(x, 4) for x in row] for row in v.tolist()]
        return out
    return embed


def hf_generate(tok, model):
    """Batched sampling with the Qwen chat template, thinking off."""
    import torch

    def generate(prompts, max_new_tokens):
        chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False) for p in prompts]
        enc = tok(chats, return_tensors="pt", padding=True).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **SAMPLING)
        return [t.strip() for t in tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return generate
