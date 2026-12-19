"""Theme picking and prompt formatting on a real couplet (Ghalib: دل ناداں تجھے ہوا کیا ہے)."""
from collections import Counter

from dataset.format_examples import build_completion, build_prompt, special_tokens
from dataset.themes import pick_theme, themes_in

COUPLET = {"behr": "M3", "radif": "ہے", "qafia": "کیا",
           "misra_1": "دلِ ناداں تجھے ہوا کیا ہے", "misra_2": "آخر اس درد کی دوا کیا ہے"}


def test_themes_found_with_qafia_and_radif_skipped() -> None:
    assert themes_in(COUPLET) == {"دل", "درد", "دوا"}   # ہوا is a verb here, not "wind"


def test_rarest_theme_wins() -> None:
    counts = Counter({"دل": 3000, "درد": 450, "دوا": 40})
    assert pick_theme(COUPLET, counts) == "دوا"


def test_s2_prompt_and_completion() -> None:
    # The qafia token carries rhyme words from other shers of the ghazal, not the couplet's own کیا.
    record = {**COUPLET, "theme": "دوا", "qafia_examples": "ماجرا مدعا"}
    fields = ("behr", "radif", "qafia", "theme")
    assert build_prompt(record, fields) == (
        "<behr=M3> <radif>ہے</radif> <qafia>ماجرا مدعا</qafia> <theme>دوا</theme> <m1>")
    assert build_completion(record) == " دلِ ناداں تجھے ہوا کیا ہے <sep> آخر اس درد کی دوا کیا ہے <end>"


def test_s1_prompt_has_no_control_tokens() -> None:
    assert build_prompt({**COUPLET, "theme": ""}, ()) == "<m1>"


def test_empty_radif_keeps_its_tags() -> None:
    record = {**COUPLET, "radif": "", "theme": ""}
    assert "<radif></radif>" in build_prompt(record, ("radif",))


def test_special_tokens_cover_every_behr() -> None:
    tokens = special_tokens()
    assert [t for t in tokens if t.startswith("<behr=")] == [f"<behr=M{i}>" for i in range(1, 6)]


def test_s0_instruction_spells_out_the_form() -> None:
    from dataset.zero_shot_prompts import build_instruction
    text = build_instruction({**COUPLET, "theme": "دوا"})
    assert "فاعلاتن مفاعلن فعِلُن" in text and "2122 1212 112" in text
    assert '"ہے"' in text and '"کیا"' in text and "Theme: دوا." in text


def test_s0_instruction_without_radif_ends_on_qafia() -> None:
    from dataset.zero_shot_prompts import build_instruction
    text = build_instruction({**COUPLET, "radif": "", "theme": ""})
    assert "No radif" in text and "Radif:" not in text and "Theme" not in text
