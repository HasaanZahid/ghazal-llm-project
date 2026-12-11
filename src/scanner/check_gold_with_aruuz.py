"""Get a second opinion on every gold item from aruuz.com, judged by our own meter groups."""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scanner.aruuz_api import AruuzClient, codes_to_syllables  # noqa: E402
from scanner.meters import load_matcher  # noqa: E402

GOLD_DIR = Path("data/gold")
ITEMS_PATH = GOLD_DIR / "gold_items.json"
KEY_PATH = GOLD_DIR / "gold_key.json"
CACHE_PATH = GOLD_DIR / "aruuz_api_cache.json"
OUT_PATH = GOLD_DIR / "aruuz_check.json"


def aruuz_groups(client: AruuzClient, matcher, line: str) -> tuple[list[str], set[str]]:
    """aruuz.com's meter names for a line, and the groups of ours its scansions fit."""
    readings = client.taqti(line)
    groups: set[str] = set()
    for reading in readings:
        groups |= matcher.matches(codes_to_syllables(reading["codes"]))
    return [r.get("meterName", "") for r in readings], groups


def main() -> None:
    """Check each gold item with aruuz.com and summarise agreement by item kind."""
    items = json.loads(ITEMS_PATH.read_text(encoding="utf-8"))
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    plain_text = {}  # Urdu before izafat was added, to measure what izafat changes
    for line in Path("data/processed/ghazals_rq.jsonl").open(encoding="utf-8"):
        g = json.loads(line)
        for sher_ur, sher_en in zip(g["shers_ur"], g["shers_en"] or []):
            for ur, en in zip(sher_ur, sher_en):
                plain_text[en] = ur
    client, matcher = AruuzClient(CACHE_PATH), load_matcher()

    results, stats = {}, Counter()
    for n, item in enumerate(items, 1):
        k = key[item["id"]]
        names, groups = aruuz_groups(client, matcher, item["ur"])
        result = {"aruuz_meters": names, "aruuz_groups": sorted(groups),
                  "aruuz_fits_shown": k["shown_group"] in groups}
        if k["izafat"] == "added":
            _, plain_groups = aruuz_groups(client, matcher, plain_text[item["en"]])
            result["fits_shown_without_izafat"] = k["shown_group"] in plain_groups
            stats["izafat_items"] += 1
            stats["izafat_items_fit_with"] += result["aruuz_fits_shown"]
            stats["izafat_items_fit_without"] += result["fits_shown_without_izafat"]
        results[item["id"]] = result
        stats[f"{k['kind']}:n"] += 1
        stats[f"{k['kind']}:no_reading"] += not names
        stats[f"{k['kind']}:fits_shown"] += result["aruuz_fits_shown"]
        if n % 25 == 0:
            print(f"  {n}/{len(items)} checked", flush=True)

    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print("aruuz.com fits the shown meter (decoys should be low, the others high):")
    for kind in ("scanner_yes", "scanner_no", "decoy"):
        n = stats[f"{kind}:n"]
        print(f"  {kind:12s} {stats[f'{kind}:fits_shown']:3d}/{n:<3d} fit   "
              f"{stats[f'{kind}:no_reading']:3d} with no reading")
    print(f"izafat items fitting the shown meter: {stats['izafat_items_fit_with']}/"
          f"{stats['izafat_items']} with izafat written, "
          f"{stats['izafat_items_fit_without']} without")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
