"""Quality metrics on real misras (Ghalib: دل ناداں تجھے ہوا کیا ہے)."""
from eval.form_metrics import words
from eval.quality_metrics import copy_overlap, distinct_2, has_repetition, ngrams, self_bleu

GHALIB = [words("دلِ ناداں تجھے ہوا کیا ہے"), words("آخر اس درد کی دوا کیا ہے")]
OTHER = [words("ہم کو معلوم ہے جنت کی حقیقت لیکن"), words("دل کے خوش رکھنے کو غالبؔ یہ خیال اچھا ہے")]


def test_distinct_2_counts_bigrams_within_misras() -> None:
    # 5 + 6 bigrams; "کیا ہے" appears in both misras, so 10 are unique
    assert distinct_2([GHALIB]) == 10 / 11


def test_repetition_needs_a_repeated_trigram() -> None:
    assert not has_repetition(GHALIB)       # only the bigram "کیا ہے" repeats
    assert has_repetition([words("کوئی کیا ہے کوئی کیا ہے"), words("کیا ہے")])


def test_copy_overlap() -> None:
    train = set(ngrams(GHALIB[0], 4)) | set(ngrams(GHALIB[1], 4))
    assert copy_overlap(GHALIB, train) == 1.0
    assert copy_overlap(OTHER, train) == 0.0


def test_self_bleu_identical_vs_different() -> None:
    assert abs(self_bleu([GHALIB, GHALIB]) - 1.0) < 1e-9
    assert self_bleu([GHALIB, OTHER]) < 0.2
