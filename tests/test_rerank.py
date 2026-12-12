"""Candidate ranking for S3 reranking."""
from generate.rerank import rank_key


def candidate(full_form: bool, in_meter: list[bool], radif: bool, qafia: bool, sim: list[float]) -> dict:
    """A scored candidate with only the fields ranking reads."""
    return {"full_form": full_form, "in_meter": in_meter, "radif_ok": radif, "qafia_ok": qafia,
            "similarity": sim}


def test_full_form_beats_everything() -> None:
    best = candidate(True, [True, True], True, True, [1.0, 1.0])
    close = candidate(False, [True, True], True, False, [1.0, 1.0])
    assert rank_key(best, 5) > rank_key(close, 0)


def test_more_misras_in_meter_beats_rhyme() -> None:
    metrical = candidate(False, [True, False], False, False, [1.0, 0.5])
    rhymed = candidate(False, [False, False], True, True, [0.9, 0.9])
    assert rank_key(metrical, 1) > rank_key(rhymed, 0)


def test_similarity_then_earliest_sample_break_ties() -> None:
    a = candidate(False, [False, False], True, True, [0.9, 0.9])
    b = candidate(False, [False, False], True, True, [0.8, 0.9])
    assert rank_key(a, 3) > rank_key(b, 0)
    assert rank_key(a, 0) > rank_key(a, 1)
