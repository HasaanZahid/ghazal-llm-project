"""Write the hand-review page: the gold items whose answer is in doubt, plus a spot-check.

In doubt: the metric and aruuz.com disagree, or both reject a misra from a ghazal that is
in the meter (the poem says yes, both scanners say no, so both may be wrong). The
spot-check is a random sample of the rest, to confirm that agreement means correct.

The page shows the misra and the proposed meter, never a scanner's verdict, so the
reviewer isn't anchored by it.
"""
import json
import random
from pathlib import Path

GOLD_DIR = Path("data/gold")
ITEMS_PATH = GOLD_DIR / "gold_items.json"
KEY_PATH = GOLD_DIR / "gold_key.json"
VERDICTS_PATH = GOLD_DIR / "gold_verdicts.json"
REVIEW_IDS_PATH = GOLD_DIR / "gold_review_ids.json"   # which items went on the page and why
PAGE_PATH = GOLD_DIR / "gold_review.html"
TEMPLATE_PATH = Path(__file__).with_name("gold_review_template.html")
SPOT_CHECK = 20
SEED = 7


def main() -> None:
    """Choose the items to review, write the page and the list of chosen ids."""
    random.seed(SEED)
    items = json.loads(ITEMS_PATH.read_text(encoding="utf-8"))
    verdicts = json.loads(VERDICTS_PATH.read_text(encoding="utf-8"))
    key = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    reasons = {}
    for item in items:
        v = verdicts[item["id"]]
        if v["ours_ur"] != v["aruuz"]:
            reasons[item["id"]] = "disagree"
        elif key[item["id"]]["kind"] == "in_meter" and not v["aruuz"]:
            reasons[item["id"]] = "both_reject_in_meter"
    rest = [it["id"] for it in items if it["id"] not in reasons]
    for item_id in random.sample(rest, min(SPOT_CHECK, len(rest))):
        reasons[item_id] = "spot_check"
    review = [it for it in items if it["id"] in reasons]
    random.shuffle(review)  # mix the kinds so the reviewer can't tell them apart

    REVIEW_IDS_PATH.write_text(json.dumps(reasons, indent=1), encoding="utf-8")
    # The page is opened from disk (file://), where fetch() is blocked, so the items are inlined.
    page = TEMPLATE_PATH.read_text(encoding="utf-8").replace(
        "__ITEMS_JSON__", json.dumps(review, ensure_ascii=False).replace("</", "<\\/"))
    PAGE_PATH.write_text(page, encoding="utf-8")
    counts = {r: list(reasons.values()).count(r) for r in sorted(set(reasons.values()))}
    print(f"gold items: {len(items)}   to review: {len(review)}   {counts}")
    print(f"not reviewed (agreement taken as the answer): {len(items) - len(review)}")
    print(f"wrote {PAGE_PATH} and {REVIEW_IDS_PATH}")


if __name__ == "__main__":
    main()
