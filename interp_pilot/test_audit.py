import pytest

import audit


def test_overlap_stops():
    train = {("H1", "A"): "You plan every week ahead on a calendar and always keep your desk perfectly tidy and clear."}
    held = {("H1", "B"): "Unlike others you plan every week ahead on a calendar and always keep your desk neat."}
    with pytest.raises(SystemExit):
        audit.check_heldout_overlap("C", train, held)
    audit.check_heldout_overlap("C", train, {("H1", "B"): "Lists help. Mornings start early. Bills get paid on time."})


def test_scene_repeat_stops():
    with pytest.raises(SystemExit):
        audit.check_scenes({"a.json": [{"id": "x", "text": "same words here"}], "b.json": [{"id": "y", "text": "same words here"}]})


def test_counts_real():
    result = audit.audit(write=False)
    assert result["train_texts"] == {"O": 19, "C": 15, "E": 15, "A": 11, "N": 15}
    assert all(result["counts"]["probe_val"]["B"][d]["cells"] == 9 for d in "OCEAN")
    assert result["max_shared_8grams_heldout_vs_train"] == 0


def test_max_overlap_is_computed():
    result = audit.audit(write=False)
    assert result["max_shared_8grams_heldout_vs_train"] == max(r[2] for d in "OCEAN" for r in result["overlap"][d])
