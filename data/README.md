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
| `src/scanner/lexicon.py` | `processed/ghazals_rq.jsonl` | `processed/lexicon.json` (Urdu → transliteration dictionary) |
| `src/scanner/label_behr.py` | `processed/ghazals_rq.jsonl` | `processed/ghazals_behr.jsonl` |
| `src/dataset/build_splits.py` | `processed/ghazals_behr.jsonl` | `processed/splits/{train,val,test}.jsonl` |
| `src/dataset/format_examples.py` | `processed/splits/` | `processed/formatted/<system>/<split>.jsonl`, `processed/formatted/special_tokens.json` |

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

### Behr (`label_behr.py`)

Every misra is scanned from its `en` transliteration (8,455 ghazals) or, when a ghazal has
none, from its Urdu through the dictionary (433 ghazals); 484 misras can't be scanned. A
ghazal is labelled with the meter group most of its misras fit if that share is at least
80% (`BEHR_MIN_SHARE`). A couplet is kept only if both its misras fit (`COUPLET_REQUIRE_MATCH`).

Ghazals / couplets kept per target meter, by ghazal-level threshold:

| Threshold | M1 | M2 | M3 | M4 | M5 | Other meters |
|---|---|---|---|---|---|---|
| 70% | 609 / 3,871 | 543 / 3,394 | 1,035 / 7,129 | 1,491 / 9,491 | 1,399 / 8,929 | 3,400 / 21,596 |
| **80% (used)** | 595 / 3,807 | 525 / 3,330 | 1,028 / 7,099 | 1,463 / 9,371 | 1,375 / 8,825 | 3,265 / 21,052 |
| 90% | 536 / 3,504 | 466 / 3,019 | 978 / 6,821 | 1,328 / 8,699 | 1,254 / 8,229 | 2,867 / 19,058 |
| 100% | 347 / 2,282 | 314 / 1,999 | 735 / 5,102 | 943 / 6,227 | 894 / 5,829 | 1,923 / 12,646 |

637 ghazals reach no group at 80% (including 50 with no scannable misra).

Scanner accuracy is in `results/scanner_on_gold.json` (gold set, 96.0% for the metric,
95.5% for the transliteration scanner) and `results/scanner_on_aruuz_selection.json`
(aruuz.com's meter-labelled poems, 93.5%).

### Splits (`build_splits.py`)

Whole ghazals go to one split. Val and test hold 100 couplets per behr; train is capped at
6,000 per behr (`TRAIN_COUPLETS_PER_BEHR`).

| Split | M1 | M2 | M3 | M4 | M5 | Couplets | Ghazals |
|---|---|---|---|---|---|---|---|
| train | 3,591 | 3,109 | 6,000 | 6,000 | 6,000 | 24,700 | 4,815 |
| val | 100 | 100 | 100 | 100 | 100 | 500 | 79 |
| test | 100 | 100 | 100 | 100 | 100 | 500 | 76 |

Couplets dropped: 2,376 by the couplet filter, 2 without a qafia, 30 train couplets that
repeat a val/test couplet from another Rekhta ghazal, 6,668 by the train cap.

Izafat is written into the Urdu (`src/scanner/izafat.py`) so the model learns to write it:
12,363 misras gained an izafat mark, 49,824 needed none, 257 could not be aligned with their
transliteration and 2,416 have no transliteration (both kept as written).

### Formatted examples (`format_examples.py`)

Four systems, each with the same splits: `s2` (behr, radif, qafia and theme tokens),
`s2_no_behr`, `s2_no_qafia` and `s1` (no control tokens). The theme is the couplet's rarest
word from a fixed list of 136 ghazal theme words (`src/dataset/themes.py`), skipping its
qafia and radif; 73% of train couplets have one, the rest get an empty `<theme></theme>`.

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
python src/scanner/lexicon.py
python src/scanner/label_behr.py
python src/dataset/build_splits.py
python src/dataset/format_examples.py
```
