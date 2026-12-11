"""Transliterator tests with a tiny hand-made dictionary (no data files needed)."""
from scanner.lexicon import Transliterator, join_tokens

LEXICON = {
    "words": {"دل": "dil", "ناداں": "nādāñ", "تجھے": "tujhe", "غم": "ġham", "سود": "sūd",
              "و": "o", "زیاں": "ziyāñ", "شوخی": "shoḳhī", "تحریر": "tahrīr", "جائے": "jaa.e",
              "ہو": "ho", "کر": "kar", "پیٹ": "peṭ", "انہیں": "unheñ", "خوبی": "ḳhūbī"},
    "izafat_pairs": ["دل ناداں", "غم سود"],
}


def test_unwritten_izafat_is_restored_from_word_pairs() -> None:
    en, unknown = Transliterator(LEXICON).transliterate("دل ناداں تجھے")
    assert (en, unknown) == ("dil-e-nādāñ tujhe", [])


def test_written_izafat_is_read() -> None:
    en, _ = Transliterator(LEXICON).transliterate("شوخیِ تحریر")
    assert en == "shoḳhī-e-tahrīr"


def test_conjunction_links_its_neighbours() -> None:
    en, _ = Transliterator(LEXICON).transliterate("غم سود و زیاں")
    assert en == "ġham-e-sūd-o-ziyāñ"


def test_verb_ending_in_ye_hamza_is_not_taken_for_izafat() -> None:
    en, _ = Transliterator(LEXICON).transliterate("دل جائے")
    assert en == "dil jaa.e"


def test_unknown_words_are_reported_not_guessed() -> None:
    assert Transliterator(LEXICON).transliterate("دل کتاب") == (None, ["کتاب"])


def test_trailing_izafat_is_dropped() -> None:
    assert join_tokens([("dil", True)]) == "dil"


def test_invisible_marks_and_variant_letters_are_ignored() -> None:
    en, _ = Transliterator(LEXICON).transliterate("دل\u200b جاۓ")
    assert en == "dil jaa.e"


def test_spelling_variant_is_found() -> None:
    assert Transliterator(LEXICON).lookup("انھیں") == ["unheñ"]


def test_suffix_on_known_stem() -> None:
    assert Transliterator(LEXICON).lookup("پیٹوں") == ["peṭoñ"]


def test_words_written_without_a_space_are_split() -> None:
    en, _ = Transliterator(LEXICON).transliterate("ہوکر")
    assert en == "ho kar"


def test_izafat_written_as_bare_hamza_ye() -> None:
    en, _ = Transliterator(LEXICON).transliterate("خوبئ تحریر")
    assert en == "ḳhūbī-e-tahrīr"
