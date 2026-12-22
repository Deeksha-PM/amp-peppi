"""Calculate the paired-sequence features expected by the saved model.

Drop-in replacement for the previous descriptor-only module. The public API is
unchanged -- load_model() and extract_features() -- so app code calling

    model = load_model()
    X = extract_features(frame, model)
    p = model.predict_proba(X)[:, 1]

keeps working. What changed is the representation underneath:

  peptide side   564 sequence descriptors (AAC, AC, CT, CTD, SSP, PHYS), looked
                 up by sequence from model/peptide_descriptors.npz. They are NOT
                 recomputed: the descriptor implementation on disk no longer
                 reproduces the cache the model was trained on (331 of 564
                 columns differ), so a novel peptide is rejected rather than
                 silently encoded with the wrong values.
  target side    640-d mean-pooled ESM-2 t30-150M embedding, computed live, so
                 any protein sequence is accepted.
  pairing        concatenation -> 1,204 features, float32.

The ESM-2 pooling reproduces scripts/extract_embeddings.py exactly: mean over
final-layer residue states EXCLUDING CLS, EOS and padding, no pooler head, and
sequences longer than 1024 residues split into consecutive non-overlapping
chunks pooled and then combined weighted by chunk length.
"""
from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

AMP_MIN_LEN, AMP_MAX_LEN = 5, 50
PROTEIN_MIN_LEN, PROTEIN_MAX_LEN = 51, 1500

ESM_CHECKPOINT = "facebook/esm2_t30_150M_UR50D"
ESM_WINDOW = 1024               # residues per chunk, as in extract_embeddings.py
FEATURE_DTYPE = np.float32      # must match training; float64 flips borderline pairs

_HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = _HERE / "model" / "model.pkl"
DEFAULT_PEPTIDE_PATH = _HERE / "model" / "peptide_descriptors.npz"


# --------------------------------------------------------------------------- #
# sequence handling
# --------------------------------------------------------------------------- #
def _normalise_sequence(sequence: object, column: str, row: int) -> str:
    if pd.isna(sequence):
        raise ValueError(f"Missing {column} at input row {row}.")
    normalised = "".join(str(sequence).split()).upper()
    if not normalised:
        raise ValueError(f"Empty {column} at input row {row}.")
    invalid = sorted(set(normalised) - set(AMINO_ACIDS))
    if invalid:
        raise ValueError(
            f"Unsupported residue(s) in {column} at input row {row}: {invalid}. "
            "Only the 20 standard amino-acid letters are supported."
        )
    return normalised


def _check_length(sequence: str, lo: int, hi: int, what: str, row: int) -> None:
    if not lo <= len(sequence) <= hi:
        raise ValueError(
            f"{what} at input row {row} is {len(sequence)} residues; "
            f"this model accepts {lo}-{hi}."
        )


# --------------------------------------------------------------------------- #
# peptide side: lookup, never recomputed
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _peptide_table(path: str | None = None):
    p = Path(path) if path else DEFAULT_PEPTIDE_PATH
    if not p.is_file():
        raise FileNotFoundError(
            f"Peptide descriptor table not found. Expected it at: {p}. "
            "Place peptide_descriptors.npz in the model folder."
        )
    z = np.load(p, allow_pickle=True)
    seqs = [str(s).upper() for s in z["sequences"].tolist()]
    ids = [str(s) for s in z["amp_ids"].tolist()]
    X = z["X"].astype(FEATURE_DTYPE)
    return {s: i for i, s in enumerate(seqs)}, X, ids, seqs


def known_peptides() -> list[tuple[str, str]]:
    """(amp_id, sequence) pairs the model can score. Use to populate a picker."""
    _, _, ids, seqs = _peptide_table()
    return list(zip(ids, seqs))


def _peptide_matrix(sequences: list[str]) -> np.ndarray:
    index, X, _, _ = _peptide_table()
    missing = sorted({s for s in sequences if s not in index})
    if missing:
        preview = ", ".join(s[:18] + ("..." if len(s) > 18 else "") for s in missing[:3])
        raise ValueError(
            f"{len(missing)} peptide sequence(s) are not in the model's descriptor "
            f"table and cannot be scored: {preview}. This model accepts the "
            f"{X.shape[0]} curated AMPs only; the target protein may be any sequence."
        )
    return X[[index[s] for s in sequences]]


# --------------------------------------------------------------------------- #
# target side: live ESM-2
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def _esm():
    import torch
    from transformers import AutoTokenizer, EsmModel

    tok = AutoTokenizer.from_pretrained(ESM_CHECKPOINT)
    mdl = EsmModel.from_pretrained(ESM_CHECKPOINT, add_pooling_layer=False)
    mdl.eval()
    torch.set_grad_enabled(False)
    return tok, mdl


@lru_cache(maxsize=2048)
def _embed(sequence: str) -> tuple[float, ...]:
    """Mean-pooled final-layer embedding, excluding CLS, EOS and padding."""
    import torch

    tok, mdl = _esm()
    chunks = [sequence[i:i + ESM_WINDOW] for i in range(0, len(sequence), ESM_WINDOW)]
    pooled, weights = [], []
    for chunk in chunks:
        enc = tok(chunk, return_tensors="pt", add_special_tokens=True)
        with torch.no_grad():
            h = mdl(**enc).last_hidden_state[0]          # (positions, dim)
        mask = enc["attention_mask"][0].bool().clone()
        mask[0] = False                                   # CLS
        mask[int(mask.sum()) if not mask.all() else -1] = False  # EOS
        ids = enc["input_ids"][0]
        keep = mask & (ids != tok.cls_token_id) & (ids != tok.eos_token_id) \
            & (ids != tok.pad_token_id)
        pooled.append(h[keep].mean(dim=0))
        weights.append(float(keep.sum()))
    w = torch.tensor(weights, dtype=torch.float32)
    stacked = torch.stack(pooled)
    vec = (stacked * (w / w.sum()).unsqueeze(1)).sum(dim=0)
    return tuple(vec.to(torch.float32).numpy().tolist())


@lru_cache(maxsize=1)
def _protein_table():
    """Embeddings of the curated targets, so published pairs reproduce exactly."""
    p = _HERE / "model" / "protein_embeddings.npz"
    if not p.is_file():
        return {}, None
    z = np.load(p, allow_pickle=True)
    seqs = [str(s).upper() for s in z["sequences"].tolist()]
    return {s: i for i, s in enumerate(seqs)}, z["X"].astype(FEATURE_DTYPE)


def _protein_matrix(sequences: list[str]) -> np.ndarray:
    """Cached embedding where the target is one of the curated set, else live ESM-2.

    Live encoding agrees with the cache to float32 (max |diff| ~5e-7), but tree
    splits can turn that into ~6e-3 of probability, so the cache is preferred
    wherever it applies.
    """
    index, X = _protein_table()
    out = []
    for s in sequences:
        if s in index:
            out.append(X[index[s]])
        else:
            out.append(np.asarray(_embed(s), dtype=FEATURE_DTYPE))
    return np.asarray(out, dtype=FEATURE_DTYPE)


def is_curated_target(sequence: str) -> bool:
    """True when the exact target embedding is shipped (bit-exact reproduction)."""
    index, _ = _protein_table()
    return "".join(str(sequence).split()).upper() in index


# --------------------------------------------------------------------------- #
# the fitted pipeline, wrapped so it looks like a scikit-learn estimator
# --------------------------------------------------------------------------- #
class AMPPepPIModel:
    """Preprocessing plus the 10-member XGBoost ensemble, behind predict_proba."""

    def __init__(self, bundle: dict):
        self._b = bundle
        self.threshold = float(bundle["threshold"])
        self.feature_names_in_ = np.asarray(bundle["feature_names_raw"])
        self.n_features_in_ = int(bundle["n_features_raw"])
        self.dtype = np.dtype(bundle.get("feature_dtype", "float32"))
        # Column order of predict_proba: index 0 is the non-interacting class.
        self.classes_ = np.array([0, 1], dtype=int)

    @property
    def variant(self) -> str:
        return str(self._b.get("variant", "AMP-PepPI"))

    @property
    def test_metrics(self) -> dict:
        return dict(self._b.get("test_metrics", {}))

    def _design(self, X) -> np.ndarray:
        X = np.asarray(X.to_numpy() if hasattr(X, "to_numpy") else X, dtype=self.dtype)
        if X.ndim == 1:
            X = X[None, :]
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {X.shape[1]}."
            )
        X = self._b["variance_threshold"].transform(np.nan_to_num(X, nan=0.0))
        return self._b["scaler"].transform(X)

    def predict_proba(self, X) -> np.ndarray:
        D = self._design(X)
        p = np.mean([m.predict_proba(D[:, o])[:, 1]
                     for m, o in zip(self._b["models"], self._b["orders"])], axis=0)
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= self.threshold).astype(int)


def load_model(model_path: Path | None = None) -> AMPPepPIModel:
    """Load the packaged model artifact (default: model/model.pkl)."""
    path = model_path or DEFAULT_MODEL_PATH
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found. Expected it at: {path}. "
            "Place model.pkl in the model folder."
        )
    with path.open("rb") as fh:
        bundle = pickle.load(fh)
    if not isinstance(bundle, dict) or "models" not in bundle:
        raise TypeError("model.pkl is not an AMP-PepPI bundle.")
    return AMPPepPIModel(bundle)


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def extract_features(
    frame: pd.DataFrame,
    model: AMPPepPIModel,
    amp_col: str = "amp_sequence",
    protein_col: str = "protein_sequence",
) -> pd.DataFrame:
    """Build the 1,204-column feature matrix this fitted pipeline expects."""
    missing_columns = [c for c in (amp_col, protein_col) if c not in frame.columns]
    if missing_columns:
        raise ValueError(f"Input is missing required sequence columns: {missing_columns}")

    amps, prots = [], []
    for row, (a, p) in enumerate(zip(frame[amp_col], frame[protein_col]), start=2):
        a = _normalise_sequence(a, amp_col, row)
        p = _normalise_sequence(p, protein_col, row)
        _check_length(a, AMP_MIN_LEN, AMP_MAX_LEN, "AMP sequence", row)
        _check_length(p, PROTEIN_MIN_LEN, PROTEIN_MAX_LEN, "Protein sequence", row)
        amps.append(a)
        prots.append(p)

    X = np.hstack([_peptide_matrix(amps), _protein_matrix(prots)]).astype(FEATURE_DTYPE)
    required = list(model.feature_names_in_)
    if X.shape[1] != len(required):
        raise RuntimeError(
            f"Built {X.shape[1]} features but the model expects {len(required)}."
        )
    matrix = pd.DataFrame(X, columns=required)
    if not np.isfinite(matrix.to_numpy(dtype=float)).all():
        raise ValueError("Extracted model feature matrix contains non-finite values.")
    return matrix
