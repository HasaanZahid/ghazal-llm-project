"""Build the blind human-rating packet: 60 couplets from real poets, S1, S2 and S3, shuffled.

The same 15 test prompts (3 per behr) are used for every source, so differences in the
ratings come from the systems, not from easier or harder prompts. Raters see only the
couplet: no system, behr, radif or qafia. The key that maps items back to systems is
written separately and must not be sent to raters.

Outputs (data/, not committed):
  data/human_eval/rating_page.html   send this to each rater; it works offline
  data/human_eval/key.json           item id → system, prompt and behr (keep private)
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import TARGET_METERS  # noqa: E402
from eval.form_metrics import GENERATIONS_DIR, REPO_ID, parse_couplet  # noqa: E402

TEST_PATH = Path("data/processed/splits/test.jsonl")
OUT_DIR = Path("data/human_eval")
PAGE_PATH = OUT_DIR / "rating_page.html"
KEY_PATH = OUT_DIR / "key.json"
TEMPLATE_PATH = Path(__file__).with_name("human_rating_template.html")
SYSTEMS = ("ref", "s1", "s2", "s3")   # ref = the real couplet the prompt came from
PROMPTS_PER_BEHR = 3                  # 5 behrs × 3 prompts × 4 sources = 60 couplets
SEED = 11
STORE_KEY = "ghazal_human_eval_v1"    # bump if the packet is rebuilt with other items


def prompt_key(row: dict) -> tuple[str, int]:
    """A test prompt's identity across files."""
    return row["ghazal_id"], row["sher"]


def system_couplets(system: str) -> dict[tuple, tuple[str, str] | None]:
    """Each test prompt's parsed couplet for one system (S3 is local, the rest on the Hub)."""
    local = GENERATIONS_DIR / f"{system}_test.jsonl"
    if local.exists():
        path = local
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(REPO_ID, f"generations/{system}/test.jsonl", repo_type="dataset"))
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    return {prompt_key(r): parse_couplet(r["output"]) for r in rows}


def main() -> None:
    """Pick the prompts, gather each source's couplet, shuffle, write the page and the key."""
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(SEED)
    test = [json.loads(line) for line in TEST_PATH.open(encoding="utf-8")]
    couplets = {"ref": {prompt_key(r): (r["misra_1"], r["misra_2"]) for r in test}}
    for system in SYSTEMS[1:]:
        couplets[system] = system_couplets(system)

    # Only prompts every system answered with two misras, so each prompt has all four sources.
    usable = [r for r in test if all(couplets[s].get(prompt_key(r)) for s in SYSTEMS)]
    chosen = []
    for behr in TARGET_METERS:
        pool = [r for r in usable if r["behr"] == behr]
        chosen += rng.sample(pool, PROMPTS_PER_BEHR)

    entries = [(system, r) for r in chosen for system in SYSTEMS]
    rng.shuffle(entries)
    items, key = [], {}
    for n, (system, row) in enumerate(entries, 1):
        item_id = f"c{n:02d}"
        misra_1, misra_2 = couplets[system][prompt_key(row)]
        items.append({"id": item_id, "misra_1": misra_1, "misra_2": misra_2})
        key[item_id] = {"system": system, "behr": row["behr"], "ghazal_id": row["ghazal_id"],
                        "sher": row["sher"]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Opened from disk (file://), where fetch() is blocked, so the items are inlined.
    page = (TEMPLATE_PATH.read_text(encoding="utf-8")
            .replace("__ITEMS_JSON__", json.dumps(items, ensure_ascii=False).replace("</", "<\\/"))
            .replace("__STORE_KEY__", STORE_KEY)
            .replace("__N_ITEMS__", str(len(items))))
    PAGE_PATH.write_text(page, encoding="utf-8")
    KEY_PATH.write_text(json.dumps({"packet": STORE_KEY, "items": key}, indent=1), encoding="utf-8")

    per_system = Counter(k["system"] for k in key.values())
    per_behr = Counter(k["behr"] for k in key.values())
    print(f"test prompts: {len(test)}   usable (all sources parsed): {len(usable)}   "
          f"chosen: {len(chosen)} ({PROMPTS_PER_BEHR} per behr)")
    print(f"couplets: {len(items)}   per source: {dict(per_system)}   per behr: {dict(per_behr)}")
    print(f"wrote {PAGE_PATH} (send to raters) and {KEY_PATH} (keep private)")


if __name__ == "__main__":
    main()
