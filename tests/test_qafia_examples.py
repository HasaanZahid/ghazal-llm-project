"""Tests for the qafia example words, on a real ghazal's qafias (inkār, dīdār, gār, bāzār, ḳharīdār)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dataset.qafia_examples import fits_sound, pick_examples  # noqa: E402

QAFIAS = ["انکار", "دیدار", "گار", "بازار", "خریدار", "کرتا"]
INFO = {"sound": "ār", "read": ["inkār", "dīdār", "gār", "bāzār", "ḳharīdār", "kartā"]}


def test_examples_rhyme_and_exclude_the_couplets_own_word() -> None:
    """Two words from other shers, never the couplet's own word, never one off the sound."""
    examples = pick_examples("g1", 4, QAFIAS, INFO)
    assert len(examples) == 2
    assert "خریدار" not in examples
    assert "کرتا" not in examples


def test_examples_are_the_same_on_every_rebuild() -> None:
    """Seeded per couplet, so all systems see the same prompt."""
    assert pick_examples("g1", 0, QAFIAS, INFO) == pick_examples("g1", 0, QAFIAS, INFO)


def test_no_examples_without_a_sound() -> None:
    """A ghazal with no shared rhyme ending gets an empty qafia token."""
    assert pick_examples("g1", 0, QAFIAS, None) == []


def test_fits_sound_flags_only_read_words_off_the_sound() -> None:
    """kartā doesn't end in ār; an unreadable word is given the benefit of the doubt."""
    assert fits_sound(1, INFO)
    assert not fits_sound(5, INFO)
    assert fits_sound(0, {"sound": "ār", "read": [None]})
