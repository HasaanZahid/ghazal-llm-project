import json, os, re, unicodedata
from collections import Counter

RAW = "data/raw/rekhta_all_poets_ghazals.json"
OUT = "data/processed/ghazals.jsonl"
os.makedirs("data/processed", exist_ok=True)

def clean_ur(t):
    t = unicodedata.normalize("NFC", t).replace("\u0614", "")   # remove takhallus sign ؔ
    return re.sub(r"[ \t]+", " ", t).strip()

def split_shers(text):
    """Blank line = new sher; each line inside = one misra."""
    return [[l.strip() for l in block.split("\n") if l.strip()]
            for block in re.split(r"\n\s*\n", text.strip()) if block.strip()]

data = json.load(open(RAW, encoding="utf-8"))
stats, sizes = Counter(), Counter()

with open(OUT, "w", encoding="utf-8") as out:
    for poet_url, ghazals in data.items():
        stats["poets"] += 1
        if not ghazals:
            stats["poets_empty"] += 1
            continue
        for g_url, g in ghazals.items():
            stats["ghazals_raw"] += 1
            if not isinstance(g, dict):
                stats["drop_bad_record"] += 1
                continue
            ur = (g.get("ur") or "").strip()
            en = (g.get("en") or "").strip()
            if not ur:
                stats["drop_no_urdu"] += 1
                continue
            ur_sh = split_shers(clean_ur(ur))
            if any(len(s) != 2 for s in ur_sh):
                stats["drop_not_2_misras"] += 1
                continue
            en_sh = split_shers(en) if en else []
            if len(en_sh) != len(ur_sh) or any(len(s) != 2 for s in en_sh):
                stats["en_misaligned"] += 1
                en_sh = None
            out.write(json.dumps({
                "id": g_url.rstrip("/").rsplit("/", 1)[-1],
                "poet": poet_url.rstrip("/").rsplit("/", 1)[-1],
                "url": g_url,
                "shers_ur": ur_sh,
                "shers_en": en_sh,
            }, ensure_ascii=False) + "\n")
            stats["ghazals_kept"] += 1
            stats["shers"] += len(ur_sh)
            sizes[len(ur_sh)] += 1

for k, v in stats.items():
    print(f"{k:20s} {v}")
print("misras:", stats["shers"] * 2)
print("shers per ghazal (top 10):", sizes.most_common(10))