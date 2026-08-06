# Aqueous Solubility Prediction (ESOL)

Predicting aqueous solubility (logS) from molecular structure on the
Delaney/ESOL dataset, with an emphasis on **honest evaluation**: the headline
number is measured under a Bemis-Murcko scaffold split, not a random split.

**Best model: XGBoost on descriptors + Morgan fingerprints — RMSE 0.905, MAE 0.683, R² 0.802**
(scaffold split, n = 226 held-out molecules)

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

**(A+B)** — concatenated.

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

Baseline for reference: predicting the training mean gives RMSE 2.24 on the
scaffold test set (2.06 on the random one).

### Four findings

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
on 2048-dimensional input collapses to 7.43 — with p approaching n, the
unregularized fit memorizes the training set. Ridge recovers much of it (2.12),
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

## Repository layout

```
.
├── notebooks/esol.ipynb      # end-to-end analysis, runs top to bottom
├── src/
│   ├── features.py           # SMILES -> descriptors + Morgan fingerprints
│   ├── splits.py             # scaffold_split, random_split
│   └── models.py             # model zoo, evaluate, compare
├── figures/esol_results.png
├── results/
│   ├── esol_model_comparison.csv
│   └── esol_test_predictions.csv
└── requirements.txt
```

## Reproducing

```bash
pip install -r requirements.txt
jupyter notebook notebooks/esol.ipynb    # Restart & Run All
```

The data is read directly from the DeepChem URL; nothing to download. The
scaffold split is deterministic (no seed); random splits and model fits use
`random_state=42`.

> **macOS note:** `import xgboost` needs `libomp` (`brew install libomp`, native
> arm64 Homebrew). `src/models.py` falls back to scikit-learn's
> `HistGradientBoostingRegressor` if xgboost is unavailable — it scores 0.713
> vs 0.689 on descriptor CV, so conclusions are unchanged.

## Limitations

- Single scaffold split, not repeated — no confidence interval on 0.905.
- Scaffold disjointness is not the same as low similarity; analogues sharing no
  Murcko scaffold can still be near-neighbours by Tanimoto, so even this number
  is somewhat optimistic.
- Hyperparameters are reasonable defaults, not tuned. Tuning inside a nested CV
  loop is the correct next step.
- No melting-point or crystal-packing features (see finding 4).
- No GNN baseline.
