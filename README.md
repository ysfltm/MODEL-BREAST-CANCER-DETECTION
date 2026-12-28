<img src="assets/icon.svg" width="64" height="64" alt="">

# Breast cancer classification with a Taguchi-tuned neural network

An artificial neural network that classifies breast masses of the WDBC dataset as benign or malignant. Its design is tuned with the Taguchi method, building on [Rahman et al. (2021)](https://doi.org/10.7717/peerj-cs.344).

| Evaluation | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Held-out test set (114 patients) | 98.2% | 100% | 95.2% | 0.976 | 0.997 |
| Nested cross-validation (569 patients) | 97.9% | 99.1% | 95.3% | 0.971 | 0.996 |

The two rows measure different things. The test row scores the saved model (`results/final_model.pt`: ReLU, refined with an L9 array). The nested row scores the tuning *procedure*: the L18 study is repeated in each outer fold, without the L9 refinement, and selected tanh every time.

> Course project by Yassine Raddadi, Youssef Litaiem, Dhia Raddaoui, Anas Nafti, Nada Ben Rhouma and Mohamed Jemili for *Advanced Machine Learning*. Not for medical use.

## Run in Google Colab

1. Open [colab.research.google.com](https://colab.research.google.com), then **File > Upload notebook** and choose `breast_cancer_ann_taguchi.ipynb`.
2. Optional: upload `data/wdbc.data` in the file panel. Otherwise the notebook downloads it from UCI.
3. Choose **Runtime > Run all**.

No installation and no GPU are needed. The full study trains about 2,500 small networks: 11 to 13 minutes on a recent laptop, and probably longer on Colab's free CPU. For a quick run, set `RUN_NESTED_CV = False` in the settings cell, which skips the slowest part.

## Run locally

Requires Python 3.10 or later.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux or macOS
pip install -r requirements.txt
python src/experiment.py        # run from the project folder
```

Figures, `metrics.json` and the trained model are written to `results/`.

## Use the trained model

Run from the project folder:

```python
import sys

sys.path.insert(0, "src")
from wdbc_ann import load_model, load_wdbc

X, y, _ = load_wdbc("data/wdbc.data")
model, cost_threshold = load_model("results/final_model.pt")
print(model.predict_proba(X.to_numpy()[:5]))  # probability of malignancy
```

Only load model files you trust: the format uses Python's pickle.

## Project files

| Path | Content |
|---|---|
| `breast_cancer_ann_taguchi.ipynb` | Self-contained notebook with stored outputs |
| `src/wdbc_ann.py` | All functions |
| `src/experiment.py` | The experiment, step by step |
| `docs/report.md`, `docs/report.pdf` | Project report. Appendix A is the week 13 validation |
| `docs/explanation.md`, `docs/explanation.pdf` | Plain-language guide to every step and choice |
| `docs/presentation_outline.md` | Slide-by-slide outline and likely questions |
| `results/` | Metrics, figures and the trained model |
| `data/` | Dataset and its description |
| `tests/`, `tools/` | Unit tests; scripts that build the notebook and the PDF |

## Change the code

Edit the files in `src/`, not the notebook, which is generated from them.

```bash
pip install -r requirements-dev.txt
python -m pytest                            # unit tests
ruff check .                                # linter
python tools/check_shuffled_labels.py       # leakage check on shuffled labels
python tools/build_notebook.py --execute    # rebuild and run the notebook
python tools/build_report.py                # rebuild the PDFs in docs/ (needs Edge or Chrome)
```

## Reproducibility

All random steps use fixed seeds (`SEED = 42` for the splits). Repeated runs on the same machine give the same results. Another processor or library version can change individual trainings: in one re-run a single L18 run differed, which moved the predicted S/N gain from +2.80 to +2.66 dB and some ANOVA p-values. The selected settings, test-set error counts and nested cross-validation errors were unchanged. The stored results were produced with Python 3.12, PyTorch 2.16, NumPy 2.5 and scikit-learn 1.10.

## References

- **Dataset:** Wolberg W, Street N, Mangasarian O (1995). Breast Cancer Wisconsin (Diagnostic). [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).
- **Article:** Rahman MA et al. (2021). *PeerJ Computer Science* 7:e344. [doi:10.7717/peerj-cs.344](https://doi.org/10.7717/peerj-cs.344).
