"""Tests for the qafia sound labels, on qafia words from real ghazals."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocess.qafia_sound import normalize_sound, rhyme_ending  # noqa: E402


def test_normalize_sound_unifies_spellings() -> None:
    """Doubled vowels become one long vowel, and a final short a is read as ā."""
    assert normalize_sound("aayā") == "āyā"
    assert normalize_sound("Nāla,") == "nālā"
    assert normalize_sound("ghāv") == normalize_sound("ghāo")
    assert normalize_sound("gāñv") == "gāoñ"


def test_rhyme_ending_reads_wao_endings_as_one_sound() -> None:
    """A real ghazal rhymes ḳhizāoñ with gāñv and chhāñv."""
    words = [normalize_sound(w) for w in ["ḳhizāoñ", "gāñv", "ḳhudāoñ", "chitāoñ", "chhāñv"]]
    assert rhyme_ending(words) == "āoñ"


def test_rhyme_ending_finds_the_shared_sound() -> None:
    """Short vowels count: ہمت، فرصت، قامت share "at", not just ت."""
    assert rhyme_ending(["inkār", "dīdār", "gār", "bāzār", "ḳharīdār"]) == "ār"
    assert rhyme_ending(["himmat", "fursat", "qāmat", "rahmat", "āfat"]) == "at"
    assert rhyme_ending(["jalātā", "bulātā", "bhulātā", "jagātā", "pilātā"]) == "ātā"


def test_rhyme_ending_survives_one_odd_word() -> None:
    """An extraction slip ("class") must not erase the ghazal's sound."""
    assert rhyme_ending(["havās", "kapās", "ās", "gilās", "class"]) == "ās"


def test_rhyme_ending_empty_without_a_shared_vowel() -> None:
    """Words that only share a consonant have no qafia sound."""
    assert rhyme_ending(["din", "pan", "kathin", "jin", "gin", "ghun"]) == ""
