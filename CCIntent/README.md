# CCIntent: Leakage-Aware Intent Classification of Bangla Telecom and Banking Customer-Care Messages

Code, notebooks, labels, template-group assignments and results for the paper
*CCIntent: Leakage-Aware Intent Classification of Bangla Telecom and Banking
Customer-Care Messages* (QPAIN 2027 submission).

We labelled 2,682 Bangla sentences from a public synthetic customer-care corpus
with six intents, grouped them by template before splitting, and compared tuned
classical models with fine-tuned BanglaBERT, XLM-R and XLM-R + LoRA. We then
tested both final models on 306 messages typed by people.

> **Anonymous copy for double-blind review.** Author names, student IDs,
> institution and course details are removed. Hugging Face ids are shown as
> `<hf-username>/...`.

| Result | Value |
|---|---|
| Bag-of-words, v1 split vs template-grouped v2 split | 93.97 → 71.82 Macro-F1 |
| Character n-gram SVM, frozen v2 test | 90.23 Macro-F1 |
| SVM, 5×5 grouped cross-validation (v3) | 78.75 ± 6.86 |
| XLM-R vs SVM on 306 human-typed messages | 66.37 vs 43.67 |
| XLM-R vs SVM on 180 AI-written stress-test sentences | 74.21 vs 60.37 |

## The routing prototype

The app opens in the light theme, as in the paper, even when the computer is
set to dark mode (set `THEME_MODE=system` to follow the system instead).

| Classify a message | Train & test |
|---|---|
| ![Classify a message](docs/screenshots/app_classify.png) | ![Train and test](docs/screenshots/app_train_test.png) |

## Repository layout

```
CCIntent/
├── data/
│   ├── gold_labels.csv          final labels used in every experiment (2,682 sentences)
│   ├── master_sentences.csv     sentences with annotator and source record (split, row, audio file)
│   ├── frozen_splits.csv        template groups (v1, v2, v3) and split assignments
│   ├── masked_release.csv       labels with names and long numbers masked
│   ├── annotation/              each annotator's labels, change log, 16 adjudications
│   └── external/
│       ├── set_H_results_no_text.csv   306 human-typed messages: labels and predictions (no text)
│       └── set_S_ai_stress_test.csv    180 AI-written stress-test sentences
├── docs/screenshots/            screenshots of the prototype used in the paper
├── notebooks/
│   ├── 01_classical_models.ipynb   grouping, leakage audit, classical models, CV, errors
│   ├── 02_transformers.ipynb       BanglaBERT, XLM-R, LoRA, calibration, robustness
│   ├── 03_external_test.ipynb      evaluation on sets H and S
│   ├── 04_demo_app_colab.ipynb     runs the routing prototype in Colab
│   └── 05_paper_figures.ipynb      redraws the paper's CV and external-test figures
├── results/
│   ├── classical/               all classical-model outputs (see results/classical/INDEX.md)
│   └── external/                external-test summaries, breakdowns and confusion matrices (sets H and S)
└── app/
    ├── gradio/                  Gradio routing prototype (app.py)
    └── web/index.html           browser version of the SVM (open in any browser)
```

## Reproducing the results

| Paper section | Notebook | Runtime |
|---|---|---|
| Template leakage, classical models, grouped CV, error analysis (§IV-A–C) | `01_classical_models.ipynb` | CPU |
| Transformers, calibration, robustness (§IV-B–C) | `02_transformers.ipynb` | GPU (Colab T4 is enough) |
| Messages typed by people, stress test (§IV-D) | `03_external_test.ipynb` | CPU (GPU only if XLM-R is re-run) |
| Routing prototype (§IV-E) | `04_demo_app_colab.ipynb` or `app/gradio/app.py` | CPU |
| Paper figures (Figs. 2 and 4) | `05_paper_figures.ipynb` | CPU |

```bash
pip install -r requirements.txt
jupyter notebook notebooks/01_classical_models.ipynb
```

Models are selected on validation Macro-F1 only; the test split is scored once.
Transformer runs use seeds 42, 43 and 44.

Re-running notebook 01 on another machine reproduces every test result, the
selected configuration and `results/classical/results.json` exactly. A few
validation scores in `validation_selection.csv` (31 of 561 configurations, all
LinearSVM on word features with a high C, at most 0.6 points) and one Word2Vec
row (4th decimal) can differ slightly, because the solver does not fully converge
for those settings; none of them is the selected model or used in the paper.

Notes:
- Notebooks 01 and 02 read their input files directly from `data/` (nothing is
  downloaded or copied), so run them from `notebooks/` or the repository root
  (in Colab, clone the repository first). Notebook 01 writes its files to `outputs/`.
  Notebooks 01 and 02 are saved without outputs; every number they produce is in `results/`.
- The fine-tuned XLM-R is loaded from the Hugging Face Hub: set `HF_REPO`
  (notebook 02) or the `HF_MODEL_REPO` setting (notebook 03, app) to
  your copy of the model.
- Notebook 03 also reads only from this repository. Set H's text is not released,
  so H is scored from its saved predictions; the SVM is rebuilt and re-run on set S,
  and XLM-R is re-run too if `HF_MODEL_REPO` is set. Its last section checks that
  the results equal those in `results/external/`.
- Every sentence can be traced to its source record: `master_sentences.csv`
  gives the source split, row and audio file, and §4b of notebook 01 downloads
  the source corpus and checks all 2,682 sentences against it.
- `05_paper_figures.ipynb` redraws the cross-validation figure and the external-test
  confusion matrices (sets H and S) from the released files; the output matches the paper's figures exactly.

## Data source and licence

- **Source corpus:** Bengali Telecom Customer Care Synthetic Speech Dataset,
  K. K. Paul and M. N. A. Fuji (2026), CC BY 4.0, DOI
  [10.57967/hf/9153](https://doi.org/10.57967/hf/9153).
- The files in `data/` and `results/` are derived from this corpus; the changes
  we made are listed in `DATA_LICENSE.md`. Keep the attribution to the source corpus.
- **Set H text is not released.** The 306 messages were typed by volunteer
  writers; only labels, predictions and pseudonymous writer IDs are included.

## Citation

```bibtex
@inproceedings{ccintent2027,
  title     = {{CCIntent}: Leakage-Aware Intent Classification of {Bangla} Telecom and Banking Customer-Care Messages},
  booktitle = {Proc. IEEE QPAIN},
  year      = {2027}
}
```
