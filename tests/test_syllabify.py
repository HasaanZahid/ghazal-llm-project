"""Syllabifier tests on words and misras whose scansion is known."""
import pytest

from scanner.syllabify import scan_misra, syllabify_word, weight_pattern


@pytest.mark.parametrize("word, pattern", [
    ("dil", "2"),
    ("kām", "21"),        # long vowel + closing consonant: extra short beat
    ("dard", "21"),       # two closing consonants
    ("nahīñ", "12"),      # ñ after a long vowel is silent
    ("rañg", "21"),       # ñ after a short vowel is a real n
    ("tumheñ", "12"),     # mh is one aspirated letter in pronouns
    ("tanhā", "22"),      # ...but n and h are separate letters here
    ("ma.alūm", "221"),   # a.a writes ain, which closes the syllable
    ("e'tibār", "2121"),  # e' is short i + ain
    ("kuchh", "2"),       # chh is one aspirated letter
    ("koī", "22"),        # two vowels in a row: two syllables
])
def test_word_weights(word: str, pattern: str) -> None:
    assert weight_pattern(syllabify_word(word)) == pattern


def test_final_open_syllable_is_flexible() -> None:
    assert syllabify_word("ke")[-1].flexible
    assert not syllabify_word("dil")[-1].flexible


def test_izafat_takes_previous_consonant() -> None:
    syllables = scan_misra("dard-e-dil")
    assert [s.text for s in syllables] == ["dar", "de", "dil"]
    assert syllables[1].flexible


def test_alif_wasl_marks_joinable_syllables() -> None:
    syllables = scan_misra("aaḳhir is")
    assert syllables[1].text == "ḳhir" and syllables[1].flexible  # ḳhi-ris
    kaam = scan_misra("kām aayā")
    assert kaam[1].text == "m" and kaam[1].optional               # kā-mā-yā


def test_aur_final_r_is_optional() -> None:
    assert syllabify_word("aur")[-1].optional


def test_urdu_script_in_en_field_is_unscannable() -> None:
    assert scan_misra("دل ناداں") is None
