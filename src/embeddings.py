"""ChemBERTa embeddings: SMILES -> frozen transformer representations.

ChemBERTa is a RoBERTa trained with masked-language-modelling on SMILES
strings from ZINC. It is used here strictly as a frozen feature extractor, so
the embeddings form a third feature set alongside the RDKit descriptors and
Morgan fingerprints, evaluated under the same splits and the same model zoo.

Running this in the same process as XGBoost segfaults on macOS: PyTorch and
XGBoost each ship their own copy of libomp, and two OpenMP runtimes in one
process corrupt the shared thread-pool state (the crash lands in
__kmp_allocate_task_team). So `load_or_compute` shells out to a fresh
interpreter -- `python -m src.embeddings` -- and caches the result. Nothing
that imports this module's torch path ever shares an address space with the
regressors.
"""
import os
import subprocess
import sys

import numpy as np

MODEL_NAME = "seyonec/ChemBERTa-zinc-base-v1"
POOLINGS = ("mean", "cls")


def _select_device(device=None):
    import torch
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _pool(hidden, attention_mask, how):
    """Reduce (batch, tokens, dim) to (batch, dim).

    Mean pooling is masked: padding tokens would otherwise drag every vector
    toward the padding embedding by an amount that depends on how long the
    longest SMILES in the batch happens to be, making the features a function
    of batch composition rather than of the molecule.
    """
    if how == "cls":
        return hidden[:, 0]
    if how == "mean":
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    raise ValueError(f"unknown pooling: {how}")


def embed_smiles(smiles_list, poolings=POOLINGS, model_name=MODEL_NAME,
                 batch_size=64, device=None, max_length=512, verbose=True):
    """Frozen ChemBERTa embeddings for a list of SMILES.

    Returns {pooling: (n_molecules, hidden_size) array}. Both poolings come
    from the same forward pass, so asking for both costs nothing extra.

    The model runs in eval mode under no_grad, so the output is a
    deterministic function of the input strings -- no seed required.

    Import torch lazily: see the module docstring for why nothing here may be
    imported alongside XGBoost.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = _select_device(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()

    smiles_list = [str(s).strip() for s in smiles_list]
    out = {p: [] for p in poolings}

    with torch.no_grad():
        for start in range(0, len(smiles_list), batch_size):
            batch = smiles_list[start:start + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt").to(device)
            hidden = model(**enc).last_hidden_state
            for p in poolings:
                out[p].append(_pool(hidden, enc["attention_mask"], p).cpu().numpy())

    if verbose:
        print(f"[embed] {len(smiles_list)} molecules on {device.type} "
              f"-> {model.config.hidden_size}-dim")
    return {p: np.vstack(v) for p, v in out.items()}


def token_lengths(smiles_list, model_name=MODEL_NAME):
    """Token count per SMILES -- to confirm nothing is silently truncated.

    Called inside the subprocess and cached alongside the embeddings, so a
    caller can check for truncation without importing transformers (and with
    it torch) into a process that also fits XGBoost.
    """
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    return np.array([len(tokenizer(str(s).strip())["input_ids"]) for s in smiles_list])


def load_or_compute(smiles_list, cache_path, model_name=MODEL_NAME, verbose=True):
    """Return cached embeddings, computing them in a subprocess if absent.

    The subprocess is the point: it keeps PyTorch's OpenMP runtime out of the
    process that later fits XGBoost. Delete the cache file to recompute.

    Paths are made absolute before the hand-off, since the child runs with the
    project root as its working directory rather than the caller's.
    """
    cache_path = os.path.abspath(cache_path)
    if os.path.exists(cache_path):
        cached = np.load(cache_path)
        if verbose:
            # printed relative, so an executed notebook carries no local path
            print(f"[embed] loaded cache {os.path.basename(cache_path)} "
                  f"({cached['mean'].shape[0]} molecules)")
        return {k: cached[k] for k in cached.files}

    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    smiles_file = cache_path + ".smiles.txt"
    with open(smiles_file, "w") as handle:
        handle.write("\n".join(str(s).strip() for s in smiles_list))

    if verbose:
        print(f"[embed] no cache; running {model_name} in a subprocess...")
    subprocess.run(
        [sys.executable, "-m", "src.embeddings", smiles_file, cache_path,
         "--model", model_name],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        check=True)
    os.remove(smiles_file)

    cached = np.load(cache_path)
    return {k: cached[k] for k in cached.files}


def _main(argv):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("smiles_file", help="one SMILES per line")
    parser.add_argument("out_path", help="destination .npz")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    with open(args.smiles_file) as handle:
        smiles = [line.strip() for line in handle if line.strip()]
    emb = embed_smiles(smiles, model_name=args.model,
                       batch_size=args.batch_size, device=args.device)
    emb["n_tokens"] = token_lengths(smiles, model_name=args.model)
    np.savez_compressed(args.out_path, **emb)
    print(f"[embed] wrote {os.path.basename(args.out_path)}")


if __name__ == "__main__":
    _main(sys.argv[1:])
