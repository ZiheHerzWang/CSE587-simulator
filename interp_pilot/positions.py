"""Token positions (PLAN2 amendment 2).

- P_end(d): the last token whose character span overlaps domain d's paragraph. If that token also covers separator
  characters after the paragraph (e.g. ".\n\n"), pend_merged[d] is True; it never covers later words.
- DP: the last prompt token, the "\n" after "<|im_start|>assistant". The reply is appended after it, so under causal
  attention DP's state holds no reply token.
- reply: the index range [DP+1, DP+1+L) of the reply's L content tokens (no stop token: the stored text has none).
- word_end(d): the token holding the paragraph's last ASCII letter or digit, the same rule for every paragraph
  (user, 2026-11-28); order(d): the paragraph's place (1..k) among the written paragraphs in the prompt;
  pend_token / word_end_token: [token id, token text] of those tokens.

Ids come from the fast tokenizer with add_special_tokens=False, as calib renders prompts; the reply is tokenized
separately and appended (plan 1 kept text only; tokval measures what that costs).
"""
import sys

import prompts as P


def paragraph_spans(profile, paragraphs, text):
    spans = {}
    for d in P.DOMAINS:
        cell = profile["cells"][d]
        if not cell:
            continue
        para = P.trait_text(d, cell, paragraphs)
        if text.count(para) != 1:
            sys.exit(f"{profile['id']} {d}: paragraph occurs {text.count(para)} times in the prompt, expected once")
        start = text.index(para)
        spans[d] = (start, start + len(para))
    return spans


def positions(tok, text, spans, reply=None):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = list(enc["input_ids"]), enc["offset_mapping"]
    pend, merged, span_tokens, word_end = {}, {}, {}, {}
    for d, (s, e) in spans.items():
        inside = [k for k, (a, b) in enumerate(offs) if a < e and b > s]
        pend[d], merged[d] = inside[-1], offs[inside[-1]][1] > e
        span_tokens[d] = (inside[0], inside[-1])  # first and last token of the paragraph (input-embedding baseline)
        # word end (user, 2026-11-28): the token holding the paragraph's last letter or digit, the same rule for
        # every paragraph, merged or not
        last = s + max(i for i, ch in enumerate(text[s:e]) if ch.isascii() and ch.isalnum())
        word_end[d] = next(k for k in inside if offs[k][0] <= last < offs[k][1])
    order = {d: i + 1 for i, d in enumerate(sorted(spans, key=lambda d: spans[d][0]))}
    record = lambda i: [ids[i], tok.decode([ids[i]])]
    dp = len(ids) - 1
    out = {"ids": ids, "dp": dp, "pend": pend, "pend_merged": merged, "span_tokens": span_tokens, "order": order,
           "word_end": word_end, "pend_token": {d: record(i) for d, i in pend.items()},
           "word_end_token": {d: record(i) for d, i in word_end.items()}, "reply": None}
    if reply is not None:
        r = tok(reply, add_special_tokens=False)["input_ids"]
        out["ids"], out["reply"] = ids + list(r), (dp + 1, dp + 1 + len(r))
    return out
