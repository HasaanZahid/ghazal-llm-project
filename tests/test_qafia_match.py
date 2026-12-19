"""Tests for the rhyme-based qafia check, on Ghalib's دل ناداں تجھے ہوا کیا ہے (qafias kyā, davā, mājrā)."""
from eval.qafia_match import qafia_ok
from scanner.lexicon import Transliterator

TRANSLIT = Transliterator({
    "words": {"کیا": "kyā", "دوا": "davā", "ماجرا": "mājrā", "مدعا": "mudda.ā", "دل": "dil", "تو": "to"},
    "readings": {"تو": ["to", "tū"]},
    "izafat_pairs": [],
})
GHALIB = {"sound": "ā", "examples": ["ماجرا", "مدعا"]}


def test_a_new_rhyming_word_passes() -> None:
    assert qafia_ok("کیا", GHALIB, TRANSLIT)
    assert qafia_ok("دوا", GHALIB, TRANSLIT)


def test_copying_a_prompt_example_fails() -> None:
    assert not qafia_ok("ماجرا", GHALIB, TRANSLIT)


def test_a_word_that_does_not_rhyme_fails() -> None:
    assert not qafia_ok("دل", GHALIB, TRANSLIT)
    assert not qafia_ok(None, GHALIB, TRANSLIT)


def test_any_reading_of_the_word_may_rhyme() -> None:
    """تو is usually "to", but rhymes on "ū" as "tū" (ārzū, justujū, tū)."""
    assert qafia_ok("تو", {"sound": "ū", "examples": ["آرزو"]}, TRANSLIT)


def test_unknown_word_is_judged_by_the_examples_spelling() -> None:
    """پیڑھیاں isn't in the dictionary; it ends like پتیاں and بولیاں, so it rhymes on iyāñ."""
    target = {"sound": "iyāñ", "examples": ["پتیاں", "بولیاں"]}
    assert qafia_ok("پیڑھیاں", target, TRANSLIT)
    assert not qafia_ok("سٹپٹا", target, TRANSLIT)


def test_no_sound_means_no_verdict() -> None:
    assert qafia_ok("کیا", {"sound": "", "examples": []}, TRANSLIT) is None
