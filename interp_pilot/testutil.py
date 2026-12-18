"""Test-only helpers: a tiny random OLMo 3 with the real vocabulary, for CPU tests of the model path. Never used by
production code (amendment: mocks stay isolated from experiments)."""
import json

import config


def tiny_olmo(seed=0):
    import torch
    from transformers import Olmo3Config, Olmo3ForCausalLM
    real = json.loads((config.OLMO / "config.json").read_text())
    torch.manual_seed(seed)
    cfg = Olmo3Config(vocab_size=real["vocab_size"], hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=4096,
                      layer_types=["sliding_attention", "full_attention"], sliding_window=4096)
    return Olmo3ForCausalLM(cfg).float().eval()
