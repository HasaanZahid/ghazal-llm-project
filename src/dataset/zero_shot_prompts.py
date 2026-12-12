"""Write the S0 (zero-shot) test prompts: plain instructions carrying the same facts as S2.

S0 gets no training, so its prompt spells out in words what S2's control tokens encode:
the behr (name, arkan and long/short pattern), the radif, the qafia word and the theme.
It reads the s2 test file so both systems are asked for exactly the same couplets.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import METER_CATALOGUE, RUKN_WEIGHTS, TARGET_METERS  # noqa: E402

SOURCE_PATH = Path("data/processed/formatted/s2/test.jsonl")
OUT_PATH = Path("data/processed/formatted/s0/test.jsonl")
SAMPLE_PATH = Path("data/processed/sample_s0_prompts.json")
BEHR_NAMES = {   # English names as in CLAUDE.md's target table
    "M1": "Ramal musamman mahzuf",
    "M2": "Hazaj musamman salim",
    "M3": "Khafeef musaddas makhboon",
    "M4": "Mujtass musamman makhboon mahzuf",
    "M5": "Ramal musamman makhboon mahzuf",
}


def arkan(behr: str) -> str:
    """The behr's feet in Urdu, e.g. فاعلاتن فاعلاتن فاعلاتن فاعلن."""
    bahr, form = TARGET_METERS[behr]
    return next(afail for b, f, afail in METER_CATALOGUE if (b, f) == (bahr, form))


def weights(feet: str) -> str:
    """The feet as long/short weights, so the pattern always agrees with the arkan shown."""
    return " ".join(RUKN_WEIGHTS[foot] for foot in feet.split())


def build_instruction(row: dict) -> str:
    """The zero-shot request for one couplet, in English with the Urdu facts inline."""
    behr = row["behr"]
    lines = [
        "Write one couplet (sher) of an Urdu ghazal, in Urdu script.",
        f"Meter (behr): {BEHR_NAMES[behr]}, {arkan(behr)} "
        f"({weights(arkan(behr))}; 2 = long syllable, 1 = short). Both lines must follow it.",
    ]
    if row["radif"]:
        lines.append(f"Radif: the second line must end with \"{row['radif']}\".")
        lines.append(f"Qafia: the word just before the radif must be \"{row['qafia']}\".")
    else:
        lines.append(f"No radif: the second line must end with the qafia word \"{row['qafia']}\".")
    if row["theme"]:
        lines.append(f"Theme: {row['theme']}.")
    lines.append("Reply with exactly two lines, the two misras, and nothing else.")
    return "\n".join(lines)


def main() -> None:
    """Turn every s2 test row into an S0 row, keeping its reference and labels."""
    rows = [json.loads(line) for line in SOURCE_PATH.open(encoding="utf-8")]
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    no_radif = no_theme = 0
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for row in rows:
            s0 = {**row, "prompt": build_instruction(row)}
            out.write(json.dumps(s0, ensure_ascii=False) + "\n")
            no_radif += not row["radif"]
            no_theme += not row["theme"]
    SAMPLE_PATH.write_text(json.dumps(s0, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"S0 test prompts: {len(rows)}   without radif: {no_radif}   without theme: {no_theme}")
    print(f"wrote {OUT_PATH} and {SAMPLE_PATH}")


if __name__ == "__main__":
    main()
