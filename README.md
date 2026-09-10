# Aqueous Solubility Prediction (ESOL)

Predicting aqueous solubility (logS) from molecular structure on the
Delaney/ESOL dataset, with an emphasis on **honest evaluation**: the headline
number is measured under a Bemis-Murcko scaffold split, not a random split,
and every claimed improvement is checked against a noise floor before it is
believed.

**Best model: XGBoost on descriptors + Morgan fingerprints — RMSE 0.905, MAE 0.683, R² 0.802**
(scaffold split, n = 226 held-out molecules)

Three representations are compared under that split, including a frozen
**ChemBERTa** embedding. Seven descriptors computed by RDKit beat the
768-dimensional pretrained one by 0.41 log units.

![Results](figures/esol_results.png)

---

## Why this matters

Aqueous solubility is one of the ADMET properties that determines whether a
compound is developable. It is also a well-benchmarked regression task, which
makes it a good testbed for the question this project actually asks: *how much
of a reported score is real generalization, and how much is an artifact of how
the data was split?*

## Dataset

| | |
|---|---|
| Source | [Delaney ESOL](https://github.com/deepchem/deepchem/blob/master/datasets/delaney-processed.csv) via MoleculeNet |
| Molecules | 1,128 (0 duplicate SMILES, 0 missing values, 0 RDKit parse failures) |
| Target | `measured log solubility in mols per litre` |
| Range | −11.60 to 1.58 (mean −3.05, sd 2.10) |
| Unique Murcko scaffolds | 269 |

The CSV also ships an `ESOL predicted log solubility` column — values from
Delaney's own 2004 model. It is **excluded**: using it as a feature would leak
another model's answer and inflate the score without learning anything.

## Features

**(A) RDKit descriptors (7)** — MolWt, LogP, TPSA, HDonors, HAcceptors,
RotBonds, AromRings. Interpretable, global physicochemical properties.

**(B) Morgan fingerprints (2048 bits, radius 2)** — presence/absence of local
substructures. Mean 21.5 bits set per molecule.

**(C) ChemBERTa embeddings (768-dim)** — mean-pooled and CLS-pooled hidden
states from [`seyonec/ChemBERTa-zinc-base-v1`](https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1),
a 44M-parameter RoBERTa pretrained with masked-language-modelling on ZINC
SMILES. Used **frozen** — no fine-tuning, no gradient reaches it.

**(A+B)**, **(A+C)**, **(A+B+C)** — concatenated.

## Results

All numbers are test-set RMSE in log units. Both columns use the same 1,128
molecules and the same 902/226 split sizes; only the rule that assigns a
molecule to train or test differs.

| Features | Model | Random split | Scaffold split | Overstatement |
|---|---|---|---|---|
| (A) descriptors | Linear | 0.890 | 1.259 | +42% |
| (A) descriptors | Ridge | 0.890 | 1.258 | +41% |
| (A) descriptors | RF | 0.661 | 1.023 | +55% |
| (A) descriptors | XGBoost | 0.615 | 1.037 | +69% |
| (B) Morgan | Linear | 2.156 | 4.618 | +114% |
| (B) Morgan | Ridge | 2.001 | 3.339 | +67% |
| (B) Morgan | RF | 1.142 | 1.683 | +47% |
| (B) Morgan | XGBoost | 1.109 | 1.611 | +45% |
| (A+B) combined | Linear | 2.517 | 7.426 | +195% |
| (A+B) combined | Ridge | 1.248 | 2.124 | +70% |
| (A+B) combined | RF | 0.620 | 0.962 | +55% |
| **(A+B) combined** | **XGBoost** | **0.548** | **0.905** | **+65%** |
| (C) ChemBERTa mean | Ridge | 1.539 | 2.027 | +32% |
| (C) ChemBERTa mean | XGBoost | 1.137 | 1.482 | +30% |
| (C) ChemBERTa CLS | XGBoost | 1.157 | 1.430 | +24% |
| (A+C) desc + ChemBERTa | XGBoost | 0.616 | 0.923 | +50% |
| (A+B+C) everything | XGBoost | 0.599 | 0.874 | +46% |

Baseline for reference: predicting the training mean gives RMSE 2.24 on the
scaffold test set (2.06 on the random one).

Best model per representation, scaffold split:

| Representation | dims | scaffold RMSE |
|---|---|---|
| **(A) descriptors** | **7** | **1.023** |
| (B) Morgan | 2048 | 1.611 |
| (C) ChemBERTa | 768 | 1.430 |
| (A+B) | 2055 | 0.905 |
| (A+B+C) | 2823 | 0.874 |

### Six findings

**1. Random splits overstate performance for every model** (+41% to +195%).
1,128 molecules share only 269 scaffolds — roughly 4 analogues per scaffold — so
a random split routinely places close structural analogues on both sides of the
train/test boundary. The scaffold-split column is the number that reflects
performance on genuinely new chemotypes.

**2. Descriptors beat fingerprints (1.04 vs 1.61 scaffold RMSE).**
Solubility is governed by whole-molecule properties — lipophilicity, size,
polar surface area — which the 7 descriptors encode directly. Fingerprints
record which substructures are present but not how hydrophobic the molecule is
overall. Fingerprints also carry the larger scaffold penalty, as expected for
features tied to specific substructures.

**3. Nonlinearity is worth more than feature count.** On identical descriptor
input, tree ensembles cut RMSE from 1.26 to 1.02. Meanwhile linear regression
on 2048-dimensional input collapses to 7.43 — with p (2048) well above
n (902), the unregularized fit memorizes the training set. Ridge recovers much of it (2.12),
which is where L2 regularization earns its keep.

**4. Errors are chemically interpretable — and point at a missing feature.**
Permutation importance is dominated by LogP (ΔRMSE 1.33; next highest is TPSA
at 0.13), so the model has learned the correct first-order physics. The residual
tail splits into three chemically coherent groups:

- *Sugars predicted too insoluble* (sucrose by 2.6, raffinose by 2.1 log
  units). Polyols hydrate through cooperative hydrogen-bond networks that an
  H-donor count does not capture — and `HDonors` carries near-zero importance
  (0.008).
- *High-lattice-energy solids predicted too soluble* (uric acid by 2.8,
  anthraquinone by 2.4, guanine by 2.1 log units). These are hard to dissolve because
  the crystal must be disrupted first, not because they are hydrophobic. None
  of the 7 descriptors encodes lattice energy or melting point.
- *Ionizable acids predicted too insoluble.* The single largest error on the
  test set is bromadiolone (3.1 log units), and coumatetralyl misses by 2.2 —
  both 4-hydroxycoumarins. `MolLogP` is a neutral-species partition
  coefficient, so a group that is partly ionized in water reads as more
  lipophilic than it behaves. Two molecules is suggestive, not conclusive; a
  pKa or charge-state feature is the natural test.

The second group is the known ceiling on this dataset: the General Solubility
Equation includes a melting-point term precisely for it, and ESOL ships no
melting points. Adding them is the highest-value next step.

**5. Seven hand-computed numbers beat a 44M-parameter pretrained transformer
(1.02 vs 1.43 scaffold RMSE).** A paired bootstrap over the 226 test molecules
favours descriptors on **100%** of 5,000 resamples, 95% CI on the difference
[+0.30, +0.59] — far from zero. ChemBERTa does beat Morgan fingerprints, so it
is a better learned representation than a substructure count; it just does not
approach chosen physics.

*Why?* Probe the embedding by regressing it onto each descriptor, on held-out
scaffolds:

| Probed quantity | R² from embedding |
|---|---|
| MolWt | 0.824 |
| AromRings | 0.794 |
| TPSA | 0.737 |
| **LogP** | **0.678** |
| HAcceptors | 0.673 |
| HDonors | 0.552 |
| RotBonds | 0.462 |

The embedding **has** learned the physics — approximately. Masked-language
modelling on SMILES strings recovers molecular weight at R² 0.82 without ever
being told what a molecular weight is, which is a real result for
self-supervision. But LogP comes back at 0.678, and finding 4 showed LogP
dominates this task by tenfold. **The transformer learned a blurry copy of the
number RDKit computes exactly**, and then had to predict a property that number
essentially determines. For this task, blurry is strictly worse — which also
predicts where embeddings *would* win: a property with no known closed-form
descriptor.

Adding the embedding on top of (A+B) looks like an improvement — 0.905 → 0.874
— and is not one. Averaged over eight model seeds the two are indistinguishable
(0.911 vs 0.909), the paired-bootstrap CI straddles zero [−0.034, +0.096], and
the seed spread for (A+B+C) is nearly twice as wide. **0.874 is one lucky seed
on one split.** The reported number stays 0.905.

**6. The overstatement metric, alone, ranks the dumbest model first.** Finding 1
uses `overstatement_%` to expose optimistic splits — but comparing the two
tree ensembles on each representation, ChemBERTa overstates by +17% to +30%
against the descriptors' +55% to +69%, while being worse in both columns. Pushed to the limit: **a constant predictor
that always guesses the training mean overstates by only +8.8%**, the lowest
number in the project.

The metric measures how much a representation *leans on structural analogy*,
not how well it generalizes. A model that cannot exploit near-neighbours has
little to lose when they are removed. Finding 1 survives because every model
there was compared at a fixed representation — but the number is a diagnostic,
never a score, and must be read next to the absolute scaffold RMSE.

## Repository layout

```
.
├── notebooks/esol.ipynb      # end-to-end analysis, runs top to bottom
├── src/
│   ├── features.py           # SMILES -> descriptors + Morgan fingerprints
│   ├── embeddings.py         # SMILES -> frozen ChemBERTa embeddings (+ CLI)
│   ├── splits.py             # scaffold_split, random_split
│   └── models.py             # model zoo, evaluate, compare
├── figures/esol_results.png
├── results/
│   ├── esol_model_comparison.csv
│   ├── esol_test_predictions.csv
│   └── chemberta_probe.csv
└── requirements.txt
```

## Reproducing

```bash
pip install -r requirements.txt
jupyter notebook notebooks/esol.ipynb    # Restart & Run All
```

The data is read directly from the DeepChem URL; nothing to download. The
ChemBERTa checkpoint downloads from HuggingFace on first run (~170 MB) and the
embeddings are cached to `data/chemberta_esol.npz` (gitignored, ~6 MB, about
10 s on CPU). Delete that file to recompute.

The scaffold split is deterministic (no seed); random splits and model fits use
`random_state=42`. The encoder runs under `no_grad` in eval mode, so its output
is a deterministic function of the SMILES string.

> **Why the embeddings run in a subprocess.** PyTorch and XGBoost each ship
> their own copy of `libomp`. Loading both into one process corrupts the shared
> OpenMP thread-pool state and segfaults in `__kmp_allocate_task_team` — on this
> machine it killed the Jupyter kernel outright. `load_or_compute` therefore
> shells out to `python -m src.embeddings` and caches the result, so the kernel
> that fits XGBoost never imports torch. Setting `KMP_DUPLICATE_LIB_OK` does not
> fix it; changing import order does not either.

> **macOS note:** `import xgboost` needs `libomp` (`brew install libomp`, native
> arm64 Homebrew). `src/models.py` falls back to scikit-learn's
> `HistGradientBoostingRegressor` if xgboost is unavailable — it scores 0.713
> vs 0.689 on descriptor CV, so conclusions are unchanged.

## Limitations

- Single scaffold split, not repeated — the bootstrap intervals above quantify
  test-set sampling noise, not split-to-split variability. The scaffold split
  here is deterministic, so repeating it needs a different construction
  (grouped CV over scaffolds); that is the right next step.
- Scaffold disjointness is not the same as low similarity; analogues sharing no
  Murcko scaffold can still be near-neighbours by Tanimoto, so even this number
  is somewhat optimistic.
- **The scaffold split controls what the regressor saw, not what the encoder
  saw.** ChemBERTa was pretrained on ZINC, and no check was run for overlap
  between ZINC and the 1,128 ESOL molecules. If they overlap, the embedding has
  effectively seen test-set chemotypes, and its numbers here are optimistic —
  it loses anyway, so the conclusion holds a fortiori, but a like-for-like
  comparison would need that audit.
- ChemBERTa is used frozen only. Fine-tuning was not attempted: 902 training
  molecules against 44M parameters is the wrong ratio, and a LoRA or
  last-few-layers variant is the honest version of that experiment.
- One checkpoint, one pooling pair. `ChemBERTa-77M-MLM`, MolFormer and
  a learned pooling head were not tried.
- Hyperparameters are reasonable defaults, not tuned. Tuning inside a nested CV
  loop is the correct next step.
- No melting-point or crystal-packing features (see finding 4).
- No GNN baseline — the representation comparison stops at strings, and a
  message-passing network over the molecular graph is the obvious missing arm.
