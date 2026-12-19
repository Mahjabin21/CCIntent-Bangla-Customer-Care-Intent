# Source data licence

The files in `data/` and `results/` are derived from the Bengali Telecom Customer
Care Synthetic Speech Dataset by K. K. Paul and M. N. A. Fuji (2026),
licensed under CC BY 4.0 (https://doi.org/10.57967/hf/9153), Hugging Face revision
c6109b7820a8e62937fefad3225710376d0f5c8e. `data/master_sentences.csv` names the source
record of every sentence (`source_split`, `source_row`, `source_audio`).

Changes made to the source: text extracted from the dataset records,
Unicode-normalized (NFC), split into sentences and de-duplicated; personal-data
spans (numbers and names) masked in the public copy; intent labels,
template-group assignments and train/validation/test splits added.

When you reuse these files, keep the attribution to the source corpus.

The text of the 306 human-typed messages (set H) is not included.
