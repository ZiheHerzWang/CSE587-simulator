import json

import pytest

import calib
import config
import positions
import prompts as P

PAR = P.load_paragraphs()
PROFILE = P.load_json("profiles_pull.json")[0]
SCENE = P.load_json("scenes.json")[0]
REPLY = "I nod and say, \"Sure, I'll grab it on my way back tomorrow.\""


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(config.OLMO)


def render(tok, prompt):
    return calib.chats(tok, [{"prompt": prompt}], calib.SYSTEM["olmo3"])[0]


def scene_text(tok):
    return render(tok, P.scene_prompt(P.persona(PROFILE, PAR), SCENE["text"]))


def test_dp_is_last_prompt_token(tok):
    text = scene_text(tok)
    pos = positions.positions(tok, text, positions.paragraph_spans(PROFILE, PAR, text))
    ids, dp = pos["ids"], pos["dp"]
    assert dp == len(ids) - 1
    assert [tok.decode([i]) for i in ids[dp - 2: dp + 1]] == ["<|im_start|>", "assistant", "\n"]
    with_reply = positions.positions(tok, text, positions.paragraph_spans(PROFILE, PAR, text), reply=REPLY)
    assert with_reply["dp"] == dp and with_reply["ids"][: dp + 1] == ids


@pytest.mark.parametrize("which", ["scene", "story"])
def test_pend_covers_paragraph_end(tok, which):
    text = scene_text(tok) if which == "scene" else render(tok, P.story_judge_prompt(P.traits(PROFILE, PAR)))
    spans = positions.paragraph_spans(PROFILE, PAR, text)
    assert set(spans) == {d for d, c in PROFILE["cells"].items() if c}
    offs = tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    pos = positions.positions(tok, text, spans)
    for d, (s, e) in spans.items():
        i = pos["pend"][d]
        assert offs[i][0] <= e - 1 < offs[i][1]  # the token holds the paragraph's last character
        assert offs[i + 1][0] >= e  # and the next token starts after the paragraph
        assert pos["pend_merged"][d] == (offs[i][1] > e)


def test_paragraph_found_once(tok):
    text = scene_text(tok)
    para = P.trait_text("O", PROFILE["cells"]["O"], PAR)
    with pytest.raises(SystemExit):
        positions.paragraph_spans(PROFILE, PAR, text + para)
    with pytest.raises(SystemExit):
        positions.paragraph_spans(PROFILE, PAR, text.replace(para, ""))


def test_reply_range(tok):
    text = scene_text(tok)
    pos = positions.positions(tok, text, positions.paragraph_spans(PROFILE, PAR, text), reply=REPLY)
    s, e = pos["reply"]
    assert s == pos["dp"] + 1 and e == len(pos["ids"])
    assert tok.decode(pos["ids"][s:e]) == REPLY


def test_length_under_window(tok):
    """Every plan-1 prompt + reply is shorter than OLMo's 4,096-token sliding window, so sliding and full attention
    layers see the same context."""
    longest = 0
    for line in (config.RESULTS / "scenes_olmo.jsonl").open():
        r = json.loads(line)
        n = len(tok(render(tok, r["prompt"]) + r["output"], add_special_tokens=False)["input_ids"])
        longest = max(longest, n)
    assert longest < 4096, longest


def forward(model, ids, mask=None):
    import torch
    with torch.inference_mode():
        out = model(torch.tensor(ids), attention_mask=None if mask is None else torch.tensor(mask),
                    output_hidden_states=True)
    return torch.stack(out.hidden_states, 0)


def test_dp_no_reply_leak(tok):
    import torch
    from testutil import tiny_olmo
    model = tiny_olmo()
    text = scene_text(tok)
    spans = positions.paragraph_spans(PROFILE, PAR, text)
    prompt_only = positions.positions(tok, text, spans)
    full = positions.positions(tok, text, spans, reply=REPLY)
    dp = prompt_only["dp"]
    a = forward(model, [prompt_only["ids"]])[:, 0, dp]
    b = forward(model, [full["ids"]])[:, 0, dp]
    assert torch.allclose(a, b, atol=1e-5)


def test_batched_equals_single(tok):
    import torch
    from testutil import tiny_olmo
    model = tiny_olmo()
    text = scene_text(tok)
    spans = positions.paragraph_spans(PROFILE, PAR, text)
    seqs = [positions.positions(tok, text, spans, reply=r)["ids"] for r in (REPLY, "I shrug.")]
    width = max(map(len, seqs))
    pad = tok.pad_token_id
    batch = [s + [pad] * (width - len(s)) for s in seqs]
    mask = [[1] * len(s) + [0] * (width - len(s)) for s in seqs]
    h = forward(model, batch, mask)
    for k, s in enumerate(seqs):
        single = forward(model, [s])[:, 0]
        assert torch.allclose(h[:, k, : len(s)], single, atol=1e-5)


def test_paragraph_token_span(tok):
    text = scene_text(tok)
    spans = positions.paragraph_spans(PROFILE, PAR, text)
    offs = tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    pos = positions.positions(tok, text, spans)
    for d, (s, e) in spans.items():
        first, last = pos["span_tokens"][d]
        assert last == pos["pend"][d]
        assert offs[first][0] <= s < offs[first][1]  # the first token holds the paragraph's first character
        assert offs[first - 1][1] <= s  # and the token before it ends before the paragraph


def test_order_word_end_and_token_records(tok):
    import re
    text = scene_text(tok)
    spans = positions.paragraph_spans(PROFILE, PAR, text)
    offs = tok(text, return_offsets_mapping=True, add_special_tokens=False)["offset_mapping"]
    pos = positions.positions(tok, text, spans)
    written = [d for d in PROFILE["order"] if PROFILE["cells"][d]]
    assert [pos["order"][d] for d in written] == list(range(1, len(written) + 1))  # actual order in the prompt
    for d, (s, e) in spans.items():
        last_alnum = s + max(m.start() for m in re.finditer(r"[A-Za-z0-9]", text[s:e]))
        w = pos["word_end"][d]
        assert offs[w][0] <= last_alnum < offs[w][1]  # the token holding the last letter or digit
        assert w <= pos["pend"][d]
        assert pos["pend_token"][d] == [pos["ids"][pos["pend"][d]], tok.decode([pos["ids"][pos["pend"][d]]])]
        assert pos["word_end_token"][d] == [pos["ids"][w], tok.decode([pos["ids"][w]])]
    last = written[-1]
    assert pos["pend_merged"][last] and pos["word_end"][last] < pos["pend"][last]  # ".\n\n" after the last paragraph
