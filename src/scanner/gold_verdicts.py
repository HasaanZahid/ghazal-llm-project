"""Record every scanner's verdict on each gold item: does the misra fit the shown meter?

  - ours_en:    our scanner on the Rekhta transliteration (used to label the dataset)
  - ours_ur:    the metric's rule on the Urdu with izafat written (dictionary or Aruuz Nigar)
  - ours_plain: the same rule on the Urdu as Rekhta wrote it, without the added izafat
  - aruuz:      aruuz.com's online scanner on the Urdu with izafat written
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner.aruuz_api import AruuzClient, codes_to_syllables  # noqa: E402
from scanner.lexicon import Transliterator, load_transliterator  # noqa: E402
from scanner.meters import MeterMatcher, load_matcher, misra_groups  # noqa: E402
from scanner.validate_on_aruuz_selection import NigarScanner  # noqa: E402

GOLD_DIR = Path("data/gold")
ITEMS_PATH = GOLD_DIR / "gold_items.json"
KEY_PATH = GOLD_DIR / "gold_key.json"
CACHE_PATH = GOLD_DIR / "aruuz_api_cache.json"
OUT_PATH = GOLD_DIR / "gold_verdicts.json"
VERDICTS = ("ours_en", "ours_ur", "ours_plain", "aruuz")


def metric_groups(ur: str, matcher: MeterMatcher, translit: Transliterator,
                  nigar: NigarScanner) -> set[str]:
    """Groups the metric accepts for an Urdu misra: dictionary readings or Aruuz Nigar."""
    en, _ = translit.transliterate(ur)
    lexicon = (misra_groups(matcher, en) if en else None) or set()
    return lexicon | nigar.groups(ur)


def aruuz_groups(client: AruuzClient, matcher: MeterMatcher, ur: str) -> set[str]:
    """Groups any of aruuz.com's scansions of the misra fit."""
    found: set[str] = set()
    for reading in client.taqti(ur):
        found |= matcher.matches(codes_to_syllables(reading["codes"]))
    return found


def main() -> None:
    """Score each gold item with every scanner and print agreement by item kind."""
    sys.stdout.reconfigure(encoding="utf-8")
    items = json.loads(ITEMS_PATH.read_text(encoding="utf-8"))
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    matcher, translit = load_matcher(), load_transliterator()
    nigar, client = NigarScanner(matcher), AruuzClient(CACHE_PATH)
    verdicts, stats = {}, Counter()
    for n, item in enumerate(items, 1):
        k = key[item["id"]]
        shown = k["shown_group"]
        found = {"ours_en": misra_groups(matcher, item["en"]) or set(),
                 "ours_ur": metric_groups(item["ur"], matcher, translit, nigar),
                 "ours_plain": metric_groups(k["plain_ur"], matcher, translit, nigar),
                 "aruuz": aruuz_groups(client, matcher, item["ur"])}
        verdicts[item["id"]] = {name: shown in groups for name, groups in found.items()}
        for name in VERDICTS:
            stats[f"{k['kind']}:{name}"] += verdicts[item["id"]][name]
        stats[k["kind"]] += 1
        stats["metric_vs_aruuz_disagree"] += verdicts[item["id"]]["ours_ur"] != verdicts[item["id"]]["aruuz"]
        if n % 25 == 0:
            print(f"  {n}/{len(items)} scored", flush=True)
            nigar.save()
    nigar.save()

    OUT_PATH.write_text(json.dumps(verdicts, indent=1), encoding="utf-8")
    print("share of items each scanner says fit the shown meter "
          "(in_meter should be high, decoy low):")
    print(f"  {'kind':9s} " + " ".join(f"{v:>11s}" for v in VERDICTS))
    for kind in ("in_meter", "decoy"):
        n = stats[kind]
        print(f"  {kind:9s} " + " ".join(f"{stats[f'{kind}:{v}']:4d}/{n:<3d}    " for v in VERDICTS))
    print(f"metric and aruuz.com disagree on {stats['metric_vs_aruuz_disagree']}/{len(items)} items")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
