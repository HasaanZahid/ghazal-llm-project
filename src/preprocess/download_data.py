import os, json
from huggingface_hub import hf_hub_download

RAW = "data/raw"
os.makedirs(RAW, exist_ok=True)

path = hf_hub_download(
    repo_id="Pranjalya/ghazals-nazms-shers-rekhta",
    filename="rekhta_all_poets_ghazals.json",
    repo_type="dataset",
    local_dir=RAW,
)
print("Saved:", path, "|", round(os.path.getsize(path) / 1e6, 1), "MB")

with open(path, encoding="utf-8") as f:
    data = json.load(f)
print(type(data), len(data))
first = data[list(data)[0]] if isinstance(data, dict) else data[0]
with open("data/raw/sample.json", "w", encoding="utf-8") as f:
    json.dump(first, f, ensure_ascii=False, indent=2)
print("First record written to data/raw/sample.json")