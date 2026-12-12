"""Upload the splits and formatted examples to a private Hugging Face dataset, for Colab.

Colab can't read local files, so the training notebooks load data from this repo.
Needs a write token: run `hf auth login` once first.
The repo is created private; data stays out of GitHub (see .gitignore).
"""
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi

PROCESSED_DIR = Path("data/processed")
FOLDERS = ("splits", "formatted")      # uploaded as-is, keeping their layout
DATASET_NAME = "ghazal-couplets"
SYSTEMS = ("s2", "s2_no_behr", "s2_no_qafia", "s1")
SPLITS = ("train", "val", "test")
ZERO_SHOT = "s0"                       # prompts only, no training, so test split alone


def dataset_card() -> str:
    """A README whose YAML lets `load_dataset(repo, "s2")` pick one system's files."""
    configs = []
    for name in ("couplets",) + SYSTEMS + (ZERO_SHOT,):
        folder = "splits" if name == "couplets" else f"formatted/{name}"
        splits = ("test",) if name == ZERO_SHOT else SPLITS
        configs.append(f"- config_name: {name}\n  data_files:")
        configs += [f"  - split: {s}\n    path: {folder}/{s}.jsonl" for s in splits]
    return (
        "---\n" + "configs:\n" + "\n".join(configs) + "\n---\n\n"
        "# Ghazal couplets (private)\n\n"
        "Urdu ghazal couplets labelled with behr (M1–M5), radif, qafia and a theme word,\n"
        "derived from `Pranjalya/ghazals-nazms-shers-rekhta`. Built by `src/dataset/` in\n"
        "the ghazal-llm-project repo. `couplets` holds the raw splits; each other config\n"
        "holds prompt/completion pairs for one system. `formatted/special_tokens.json`\n"
        "lists the tokens to add to the tokenizer.\n"
    )


def line_count(path: Path) -> int:
    """Number of rows in a jsonl file."""
    with path.open(encoding="utf-8") as f:
        return sum(1 for _ in f)


def main() -> None:
    """Create the private repo if needed, upload both folders and the card, then report."""
    sys.stdout.reconfigure(encoding="utf-8")
    api = HfApi()
    repo_id = f"{api.whoami()['name']}/{DATASET_NAME}"
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)

    for folder in FOLDERS:
        api.upload_folder(
            repo_id=repo_id, repo_type="dataset",
            folder_path=PROCESSED_DIR / folder, path_in_repo=folder,
            commit_message=f"Upload {folder}",
        )
    api.upload_file(
        repo_id=repo_id, repo_type="dataset",
        path_or_fileobj=dataset_card().encode("utf-8"), path_in_repo="README.md",
        commit_message="Update dataset card",
    )

    info = api.dataset_info(repo_id)
    remote = sorted(f.rfilename for f in info.siblings)
    local = sorted(
        p.relative_to(PROCESSED_DIR).as_posix()
        for folder in FOLDERS for p in (PROCESSED_DIR / folder).rglob("*") if p.is_file()
    )
    missing = [f for f in local if f not in remote]

    print(f"Repo: https://huggingface.co/datasets/{repo_id} (private={info.private})")
    print(f"Local files: {len(local)}, on the Hub: {len(remote)}, missing: {len(missing)}")
    for name in missing:
        print(f"  missing: {name}")
    print("Rows per file:")
    for name in local:
        if name.endswith(".jsonl"):
            print(f"  {name}: {line_count(PROCESSED_DIR / name):,}")
    print(json.dumps({"repo_id": repo_id, "files": len(remote)}))


if __name__ == "__main__":
    main()
