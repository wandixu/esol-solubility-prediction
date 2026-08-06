"""Featurization: SMILES -> RDKit descriptors and Morgan fingerprints."""
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

DESCRIPTOR_NAMES = ["MolWt", "LogP", "TPSA", "HDonors",
                    "HAcceptors", "RotBonds", "AromRings"]


def compute_descriptors(mol):
    """Seven interpretable physicochemical descriptors for one molecule."""
    return [
        Descriptors.MolWt(mol),
        Descriptors.MolLogP(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.NumAromaticRings(mol),
    ]


def featurize(smiles_list, targets, radius=2, n_bits=2048):
    """SMILES -> (descriptors, fingerprints, y). Unparseable SMILES are dropped.

    Descriptors and targets are appended inside the same branch so that the
    i-th feature row always corresponds to the i-th target value.
    """
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    desc_rows, fp_rows, y_kept, n_failed = [], [], [], 0

    for smi, y_val in zip(smiles_list, targets):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            n_failed += 1
            continue
        desc_rows.append(compute_descriptors(mol))
        fp_rows.append(np.array(gen.GetFingerprint(mol)))
        y_kept.append(y_val)

    if n_failed:
        print(f"[featurize] dropped {n_failed} unparseable SMILES")

    X_desc = pd.DataFrame(desc_rows, columns=DESCRIPTOR_NAMES)
    X_fp = np.array(fp_rows)
    return X_desc, X_fp, np.asarray(y_kept)
