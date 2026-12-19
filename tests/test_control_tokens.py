"""Control tokens on reserved tokens: chosen only when the vocabulary has enough, and reversible."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train.control_tokens import control_map, from_model_text, load_map, save_map, to_model_text  # noqa: E402

TOKENS = ["<behr=M1>", "<radif>", "</radif>", "<qafia>", "</qafia>", "<m1>", "<sep>", "<end>"]
PROMPT = "<behr=M1> <radif>نہیں کہ تم سے کہیں</radif> <qafia>اندھیرا</qafia> <m1>"
COMPLETION = " آنکھ اندھیرا نہیں <sep> کسی اندھیرا نہیں کہ تم سے کہیں <end>"


def test_reserved_tokens_used_when_the_vocabulary_has_them():
    vocab = {f"<unused{i}>": 6 + i for i in range(20)}
    mapping = control_map(vocab, TOKENS)
    assert mapping["<behr=M1>"] == "<unused0>" and mapping["<end>"] == "<unused7>"


def test_tokens_kept_when_there_are_too_few_reserved_ones():
    assert control_map({"<unused0>": 6}, TOKENS) == {t: t for t in TOKENS}


def test_text_round_trips_and_closing_tags_stay_distinct():
    mapping = control_map({f"<unused{i}>": i for i in range(20)}, TOKENS)
    model_text = to_model_text(PROMPT + COMPLETION, mapping)
    assert "<radif>" not in model_text and "</radif>" not in model_text
    assert model_text.count("<unused1>") == 1 and model_text.count("<unused2>") == 1
    assert from_model_text(model_text, mapping) == PROMPT + COMPLETION


def test_two_digit_reserved_names_are_not_confused():
    tokens = [f"<t{i}>" for i in range(12)]
    mapping = control_map({f"<unused{i}>": i for i in range(12)}, tokens)
    assert from_model_text("<unused1><unused11>", mapping) == "<t1><t11>"


def test_map_saved_with_the_adapter_and_old_adapters_fall_back(tmp_path):
    mapping = {"<sep>": "<unused6>"}
    save_map(mapping, tmp_path)
    assert load_map(tmp_path, ["<sep>"]) == mapping
    assert load_map(tmp_path / "missing", ["<sep>"]) == {"<sep>": "<sep>"}
