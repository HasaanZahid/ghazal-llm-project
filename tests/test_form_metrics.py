"""Reply parsing, radif/qafia checks and macro-F1 on a real couplet (Ghalib: دل ناداں تجھے ہوا کیا ہے)."""
from eval.form_metrics import macro_f1, parse_couplet, predicted_behr, rhyme_slot, same_word

M1 = "دلِ ناداں تجھے ہوا کیا ہے"
M2 = "آخر اس درد کی دوا کیا ہے"


def test_parse_control_token_reply() -> None:
    assert parse_couplet(f" {M1} <sep> {M2} <end> extra") == (M1, M2)


def test_parse_chat_reply_drops_preamble_numbering_and_quotes() -> None:
    reply = f"Here is a couplet:\n\n1. \"{M1}\"\n2. {M2}۔\nI hope you like it."
    assert parse_couplet(reply) == (M1, M2)


def test_parse_skips_echoed_arkan() -> None:
    reply = f"Hazaj musamman salim,\nمفاعیلن مفاعیلن مفاعیلن مفاعیلن،\n{M1}\n{M2}"
    assert parse_couplet(reply) == (M1, M2)
    assert parse_couplet("فعِلاتن فعِلاتن فعِلاتن فعِلن\n" + M1) is None


def test_parse_fails_on_one_line() -> None:
    assert parse_couplet(M1) is None
    assert parse_couplet(f"{M1} <sep> <end>") is None


def test_rhyme_slot_with_radif() -> None:
    assert rhyme_slot(M2, "ہے") == (True, "کیا")
    assert rhyme_slot(M2, "تھا") == (False, None)    # wrong radif: no qafia slot


def test_rhyme_slot_without_radif_is_the_last_word() -> None:
    assert rhyme_slot(M2, "") == (True, "ہے")


def test_rhyme_slot_ignores_arabic_letter_forms() -> None:
    assert rhyme_slot(M2.replace("ی", "ي"), "ہے") == (True, "کیا")


def test_same_word_is_the_old_exact_check() -> None:
    assert same_word("کیا", "کیا")
    assert not same_word("دوا", "کیا")
    assert not same_word(None, "کیا")


def test_predicted_behr_prefers_requested() -> None:
    assert predicted_behr({"M3", "M1"}, "M3") == "M3"
    assert predicted_behr({"M4"}, "M3") == "M4"
    assert predicted_behr(set(), "M3") == "none"


def test_macro_f1() -> None:
    truth = ["M1", "M1", "M2", "M2", "M3", "M4", "M5"]
    pred = ["M1", "none", "M2", "M1", "M3", "M4", "M5"]
    # M1: tp1 fp1 fn1 → 0.5; M2: tp1 fn1 → 2/3; M3–M5: 1.0
    assert abs(macro_f1(truth, pred) - (0.5 + 2 / 3 + 3) / 5) < 1e-9
