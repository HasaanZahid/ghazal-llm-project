"""Syllabifier tests on words and misras whose scansion is known."""
import pytest

from scanner.syllabify import scan_misra, scan_readings, syllabify_word, weight_pattern, word_readings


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
    ("kāġhaz", "22"),     # ġh is one letter (غ)
    ("mohabbat", "122"),  # o before h is a short u
    ("ehsās", "221"),     # e before h is a short i
    ("behad", "22"),      # ...but not in the be- prefix
    ("tavajjoh", "122"),
    ("qaa.em", "22"),     # vowel after hamza is short: qā-im
    ("ta.alluq", "122"),  # ain before a doubled consonant opens the next syllable
    ("sham.a", "21"),     # "." after a consonant is an ain starting a syllable
    ("mas.ala", "211"),
    ("e.atibār", "2121"),
    ("mo'tabar", "212"),  # o before ain is short
    ("mā'lūm", "221"),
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


def test_hamza_vowel_is_flexible_when_open() -> None:
    syllables = syllabify_word("jā.egā")
    assert syllables[1].text == "e" and syllables[1].flexible
    assert weight_pattern(syllabify_word("jaa.eñ")) == "21"   # ñ after the hamza vowel is silent


@pytest.mark.parametrize("word, alternative", [
    ("hañs", "has"),        # short vowel + ñ may be only nasal
    ("duniyā", "dunyā"),    # Rekhta's inserted i
    ("koī", "kuī"),
    ("pahuñchā", "pahchā"),
])
def test_word_readings_include_alternatives(word: str, alternative: str) -> None:
    readings = word_readings(word)
    assert readings[0] == word and alternative in readings


def test_initial_iy_is_kept() -> None:
    assert word_readings("liye") == ["liye"]


def test_scan_readings_puts_written_form_first() -> None:
    # Real misra from the dataset: duniyā must be read dun-yā to fit Mutaqarib.
    readings = scan_readings("koī aisī duniyā meñ aafat nahīñ hai")
    assert len(readings) == 4
    assert weight_pattern(readings[0]) == weight_pattern(scan_misra("koī aisī duniyā meñ aafat nahīñ hai"))
