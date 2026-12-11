# Data

The data files themselves are not committed (`raw/` and `processed/` are in `.gitignore`).
Run the commands under [Reproduce](#reproduce) to rebuild them.

## Source

- Hugging Face dataset `Pranjalya/ghazals-nazms-shers-rekhta`, file `rekhta_all_poets_ghazals.json` (32.8 MB), downloaded 2026-12-11.
- Structure: `{poet_url: {ghazal_url: {"ur", "en", "en-rm", "hi"}}}`.
- Fields we use:
  - `ur`: Urdu script, used for training, display and radif/qafia labels.
  - `en`: transliteration that marks vowel length (ā ī ū, ñ). Used for scansion in Phase 2.

## Pipeline

| Script | Reads | Writes |
|---|---|---|
| `src/preprocess/download_data.py` | Hugging Face | `raw/rekhta_all_poets_ghazals.json` |
| `src/preprocess/parse_ghazals.py` | `raw/rekhta_all_poets_ghazals.json` | `processed/ghazals.jsonl` |
| `src/preprocess/extract_radif_qafia.py` | `processed/ghazals.jsonl` | `processed/ghazals_rq.jsonl`, `processed/sample_radif_qafia.json` |

## Counts

### Parsing (`parse_ghazals.py`)

| | Count |
|---|---|
| Poets | 1,172 |
| Poets with no ghazals (`{}`) | 264 |
| Ghazals in source | 9,733 |
| Dropped: no Urdu text | 790 |
| Dropped: a sher without exactly 2 misras | 55 |
| **Ghazals kept** | **8,888** |
| **Shers** | **62,246** |
| **Misras** | **124,492** |
| Kept, but `en` not aligned with `ur` (`shers_en` = null) | 433 |

Shers per ghazal, most common: 7 (2,185), 5 (1,940), 6 (1,854), 8 (823), 9 (732).

### Radif and qafia (`extract_radif_qafia.py`)

| | Count |
|---|---|
| Ghazals with a radif | 8,548 |
| Ghair-muraddaf (empty radif) | 338 |
| Skipped: only 1 sher, so the radif can't be inferred | 2 |
| Shers labelled with a qafia | 62,244 |
| Shers without a qafia | 0 |
| Distinct radifs | 3,697 |

Radif length in words: 1 → 2,884 · 2 → 3,565 · 3 → 1,478 · 4 → 458 · 5 → 123 · 6+ → 40.

Most common radifs: ہے (401), میں (131), نہیں (119), ہیں (80), کا (78).

A random sample of 30 ghazals (`sample_radif_qafia.json`) was checked by hand and found correct.

### Behr

Added after Phase 2 (scanner).

## Fields in `processed/ghazals_rq.jsonl`

One ghazal per line.

| Field | Type | Meaning |
|---|---|---|
| `id` | str | Last part of the ghazal URL |
| `poet` | str | Last part of the poet URL |
| `url` | str | Rekhta URL of the ghazal |
| `shers_ur` | list[[str, str]] | Urdu shers, each `[misra_1, misra_2]`, takhallus sign `ؔ` removed |
| `shers_en` | list[[str, str]] or null | Transliterated shers, aligned with `shers_ur`; null if they don't line up |
| `radif` | str or null | Radif words joined by spaces; `""` for ghair-muraddaf, null if skipped |
| `qafias` | list[str] or null | Qafia word for each sher, in order; null if skipped |

## Labelling rules

- Before comparing words, punctuation, diacritics (zer, zabar, …) and invisible marks (ZWNJ, LRM) are removed. The stored misra text is unchanged.
- **Radif**: the longest run of final words shared by *all* second misras of a ghazal. It is shortened if needed so that every sher keeps at least one word for the qafia.
- **Qafia**: the word just before the radif in each second misra.

### Known limitations

- Labels are word-level. Urdu writes some verb endings as separate words (آئے گا), so a radif can start with a fragment such as گا, with جائے as the qafia.
- The strict "all second misras" rule leaves 83 ghazals ghair-muraddaf even though at least 80% of their second misras end in the same word, because one or two shers break the pattern.

## Reproduce

From the repo root, with `.venv` active:

```
python src/preprocess/download_data.py
python src/preprocess/parse_ghazals.py
python src/preprocess/extract_radif_qafia.py
```
