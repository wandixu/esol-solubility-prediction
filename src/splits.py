"""Train/test splitting strategies for molecular datasets."""
from collections import defaultdict
import numpy as np
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold(smiles, include_chirality=False):
    """Bemis-Murcko scaffold SMILES for one molecule."""
    return MurckoScaffold.MurckoScaffoldSmiles(
        smiles=smiles, includeChirality=include_chirality)


def scaffold_split(smiles_list, test_frac=0.2):
    """Split so that no Bemis-Murcko scaffold appears in both train and test.

    Scaffold groups are sorted largest-first and filled into train until the
    train quota is met; the remainder (rare scaffolds) becomes the test set.
    This is the DeepChem convention and is deterministic -- no random seed.
    """
    groups = defaultdict(list)
    for i, smi in enumerate(smiles_list):
        groups[murcko_scaffold(smi)].append(i)

    ordered = sorted(groups.values(), key=len, reverse=True)
    n_train = int(len(smiles_list) * (1 - test_frac))

    train_idx, test_idx = [], []
    for group in ordered:
        if len(train_idx) + len(group) <= n_train:
            train_idx.extend(group)
        else:
            test_idx.extend(group)
    return np.array(train_idx), np.array(test_idx)


def random_split(n, test_frac=0.2, seed=42):
    """Random split of matched size, for comparison against scaffold_split."""
    perm = np.random.default_rng(seed).permutation(n)
    n_train = int(n * (1 - test_frac))
    return perm[:n_train], perm[n_train:]
