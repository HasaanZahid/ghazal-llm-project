"""Izafat writing tests on real misras from the dataset and famous lines."""
import pytest

from scanner.izafat import add_izafat


@pytest.mark.parametrize("ur, en, expected", [
    # after a consonant: zer
    ("دل ناداں تجھے ہوا کیا ہے", "dil-e-nādāñ tujhe huā kyā hai", "دلِ ناداں تجھے ہوا کیا ہے"),
    # after ی: zer under it (as in aruuz.com's own example, شوخیِ تحریر)
    ("نقش فریادی ہے کس کی شوخی تحریر کا", "naqsh fariyādī hai kis kī shoḳhī-e-tahrīr kā",
     "نقش فریادی ہے کس کی شوخیِ تحریر کا"),
    # after a silent final he: ۂ
    ("جلوہ یار", "jalva-e-yār", "جلوۂ یار"),
    # after alef: ئے
    ("خدا سخن", "ḳhudā-e-suḳhan", "خدائے سخن"),
    # -o- is the separate word و and needs nothing added
    ("در و دیوار", "dar-o-dīvār", "در و دیوار"),
    # a compound written as one Urdu word (ba-juz = بجز) shifts the alignment
    ("بجز نقش پا لوح تربت نہیں ہے", "ba-juz naqsh-e-pā lauh-e-turbat nahīñ hai",
     "بجز نقشِ پا لوحِ تربت نہیں ہے"),
])
def test_izafat_is_written(ur: str, en: str, expected: str) -> None:
    marked, status = add_izafat(ur, en)
    assert marked == expected
    assert status in ("added", "none")


def test_no_izafat_leaves_text_unchanged() -> None:
    assert add_izafat("آخر اس درد کی دوا کیا ہے", "aaḳhir is dard kī davā kyā hai") == \
        ("آخر اس درد کی دوا کیا ہے", "none")


@pytest.mark.parametrize("ur, en", [
    ("دلِ ناداں", "dil-e-nādāñ"),
    ("تا حشر تیرا سایۂ دیوار سلامت", "tā-hashr terā sāya-e-dīvār salāmat"),
    ("اے ہجر زاد تم کو بھی ہے آرزوئے وصل", "ai hijr-zād tum ko bhī hai ārzū-e-vasl"),
])
def test_already_marked_word_is_not_marked_twice(ur: str, en: str) -> None:
    assert add_izafat(ur, en) == (ur, "added")
