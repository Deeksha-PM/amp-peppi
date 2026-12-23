"""Peptide sequence descriptors for AMP-PepPI (564 features).

Blocks, in the order the model expects them:

    AAC   20   amino-acid composition, as fractions
    AC    28   auto-covariance of 7 physicochemical scales at lags 1-4
    CT   343   conjoint triad over 7 residue classes, normalised by triad count
    CTD  147   composition / transition / distribution for 7 attributes
    SSP    9   Chou-Fasman propensities plus Biopython's 3-state fractions
    PHYS  17   physicochemical and charge-distribution properties

"""
from __future__ import annotations

import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_IDX = {a: i for i, a in enumerate(AMINO_ACIDS)}

# --------------------------------------------------------------------------- #
# AC: seven physicochemical scales, auto-covariance at lags 1-4
# --------------------------------------------------------------------------- #
AC_LAGS = (1, 2, 3, 4)

AC_SCALES: dict[str, dict[str, float]] = {
    # Kyte & Doolittle (1982), hydropathy
    "h1": dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, E=-3.5, Q=-3.5, G=-0.4,
               H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
               T=-0.7, W=-0.9, Y=-1.3, V=4.2),
    # Hopp & Woods (1981), hydrophilicity
    "h2": dict(A=-0.5, R=3.0, N=0.2, D=3.0, C=-1.0, E=3.0, Q=0.2, G=0.0,
               H=-0.5, I=-1.8, L=-1.8, K=3.0, M=-1.3, F=-2.5, P=0.0, S=0.3,
               T=-0.4, W=-3.4, Y=-2.3, V=-1.5),
    # Net charge index of side chains (Guo et al. 2008)
    "nci": dict(A=0.007187, C=-0.036610, D=-0.023820, E=0.006802, F=0.037552,
                G=0.179052, H=-0.010690, I=0.021631, K=0.017708, L=0.051672,
                M=0.002683, N=0.005392, P=0.239531, Q=0.049211, R=0.043587,
                S=0.004627, T=0.003352, V=0.057004, W=0.037977, Y=0.023599),
    # Zamyatnin (1972), residue volume
    "vol": dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, E=138.4, Q=143.8,
                G=60.1, H=153.2, I=166.7, L=166.7, K=168.6, M=162.9, F=189.9,
                P=112.7, S=89.0, T=116.1, W=227.8, Y=193.6, V=140.0),
    # Grantham (1974), polarity
    "pol": dict(A=8.1, R=10.5, N=11.6, D=13.0, C=5.5, E=12.3, Q=10.5, G=9.0,
                H=10.4, I=5.2, L=4.9, K=11.3, M=5.7, F=5.2, P=8.0, S=9.2,
                T=8.6, W=5.4, Y=6.2, V=5.9),
    # Charton & Charton (1982), polarizability
    "plz": dict(A=0.046, R=0.291, N=0.134, D=0.105, C=0.128, E=0.151, Q=0.180,
                G=0.000, H=0.230, I=0.186, L=0.186, K=0.219, M=0.221, F=0.290,
                P=0.131, S=0.062, T=0.108, W=0.409, Y=0.298, V=0.140),
    # Rose et al. (1985), mean accessible surface area
    "sasa": dict(A=1.181, R=2.560, N=1.655, D=1.587, C=1.461, E=1.862,
                 Q=1.932, G=0.881, H=2.025, I=1.810, L=1.931, K=2.258,
                 M=2.034, F=2.228, P=1.468, S=1.298, T=1.525, W=2.663,
                 Y=2.368, V=1.645),
}


def _zscored(scale: dict[str, float]) -> np.ndarray:
    """Scale values in AMINO_ACIDS order, centred and divided by the population SD."""
    v = np.array([scale[a] for a in AMINO_ACIDS], dtype=float)
    return (v - v.mean()) / v.std()


_AC_NORM = {name: _zscored(scale) for name, scale in AC_SCALES.items()}

# --------------------------------------------------------------------------- #
# CT: conjoint triad, Shen et al. (2007) seven-class grouping
# --------------------------------------------------------------------------- #
CT_GROUPS = ("AGV", "ILFP", "YMTS", "HNQW", "RK", "DE", "C")
_CT_CLASS = {a: i for i, g in enumerate(CT_GROUPS) for a in g}

# --------------------------------------------------------------------------- #
# CTD: seven attributes, standard three-group partitions
# --------------------------------------------------------------------------- #
CTD_GROUPS: dict[str, tuple[str, str, str]] = {
    "hydrophobicity": ("RKEDQN", "GASTPHY", "CLVIMFW"),
    "vdw_volume": ("GASTPDC", "NVEQIL", "MHKFRYW"),
    "polarity": ("LIFWCMVY", "PATGS", "HQRKNED"),
    "polarizability": ("GASDT", "CPNVEQIL", "KMHFRYW"),
    "charge": ("KR", "ANCQGHILMFPSTWYV", "DE"),
    "secondary_str": ("EALMQKRH", "VIYCWFT", "GNPSD"),
    "solvent_acc": ("ALFCGIVW", "RKQEND", "MPSTHY"),
}
CTD_PERCENTILES = (1, 25, 50, 75, 100)

# --------------------------------------------------------------------------- #
# SSP: Chou & Fasman (1978) conformational parameters
# --------------------------------------------------------------------------- #
CF_HELIX = dict(A=1.42, C=0.70, D=1.01, E=1.51, F=1.13, G=0.57, H=1.00,
                I=1.08, K=1.16, L=1.21, M=1.45, N=0.67, P=0.57, Q=1.11,
                R=0.98, S=0.77, T=0.83, V=1.06, W=1.08, Y=0.69)
CF_SHEET = dict(A=0.83, C=1.19, D=0.54, E=0.37, F=1.38, G=0.75, H=0.87,
                I=1.60, K=0.74, L=1.30, M=1.05, N=0.89, P=0.55, Q=1.10,
                R=0.93, S=0.75, T=1.19, V=1.70, W=1.37, Y=1.47)
CF_TURN = dict(A=0.66, C=1.19, D=1.46, E=0.74, F=0.60, G=1.56, H=0.95,
               I=0.47, K=1.01, L=0.59, M=0.60, N=1.56, P=1.52, Q=0.98,
               R=0.95, S=1.43, T=0.96, V=0.50, W=0.96, Y=1.14)

# --------------------------------------------------------------------------- #
# PHYS: residue groups
# --------------------------------------------------------------------------- #
POSITIVE = "KRH"
NEGATIVE = "DE"
CHARGED = "KRHDE"
HYDROPHOBIC = "AVLIMFWC"
POLAR = "GNQSTY"


def _ac_block(seq: str) -> dict[str, float]:
    out: dict[str, float] = {}
    enc = np.array([_IDX[a] for a in seq])
    n = len(seq)
    for name, table in _AC_NORM.items():
        x = table[enc]
        centred = x - x.mean()
        for lag in AC_LAGS:
            if n > lag:
                val = float((centred[:n - lag] * centred[lag:]).sum() / (n - lag))
            else:
                val = 0.0
            out[f"AC_{name}_lag{lag}"] = val
    return out


def _ct_block(seq: str) -> dict[str, float]:
    counts = np.zeros(343)
    for i in range(len(seq) - 2):
        counts[_CT_CLASS[seq[i]] * 49
               + _CT_CLASS[seq[i + 1]] * 7
               + _CT_CLASS[seq[i + 2]]] += 1
    total = counts.sum()
    if total:
        counts = counts / total
    return {f"CT_{i // 49}{(i // 7) % 7}{i % 7}": float(counts[i]) for i in range(343)}


def _ctd_block(seq: str) -> dict[str, float]:
    out: dict[str, float] = {}
    n = len(seq)
    for prop, groups in CTD_GROUPS.items():
        enc = [next(i for i, g in enumerate(groups) if a in g) for a in seq]
        for k in range(3):
            out[f"CTD_C_{prop}_{k}"] = enc.count(k) / n
        for a, b, tag in ((0, 1, "01"), (0, 2, "02"), (1, 2, "12")):
            t = sum(1 for i in range(n - 1) if {enc[i], enc[i + 1]} == {a, b})
            out[f"CTD_T_{prop}_{tag}"] = t / (n - 1) if n > 1 else 0.0
        for k in range(3):
            pos = [i + 1 for i, e in enumerate(enc) if e == k]
            for pct in CTD_PERCENTILES:
                if not pos:
                    out[f"CTD_D_{prop}_{k}_{pct}"] = 0.0
                else:
                    rank = min(max(int(np.ceil(len(pos) * pct / 100.0)), 1), len(pos))
                    out[f"CTD_D_{prop}_{k}_{pct}"] = pos[rank - 1] / n
    return out


def _ssp_block(seq: str, analysis: ProteinAnalysis) -> dict[str, float]:
    out: dict[str, float] = {}
    for table, name in ((CF_HELIX, "helix"), (CF_SHEET, "sheet"), (CF_TURN, "turn")):
        vals = np.array([table[a] for a in seq], dtype=float)
        out[f"SSP_mean_{name}"] = float(vals.mean())
        out[f"SSP_frac_former_{name}"] = float((vals > 1.0).mean())
    helix, turn, sheet = analysis.secondary_structure_fraction()
    out["SSP_bio_helix"] = float(helix)
    out["SSP_bio_turn"] = float(turn)
    out["SSP_bio_sheet"] = float(sheet)
    return out


def _phys_block(seq: str, analysis: ProteinAnalysis) -> dict[str, float]:
    n = len(seq)
    mole_pct = {a: 100.0 * seq.count(a) / n for a in AMINO_ACIDS}
    probs = np.array([seq.count(a) / n for a in AMINO_ACIDS])
    probs = probs[probs > 0]

    charge = np.array([1.0 if a in POSITIVE else (-1.0 if a in NEGATIVE else 0.0)
                       for a in seq])
    net_charge = float(charge.sum())
    charged_idx = np.array([i for i, a in enumerate(seq) if a in CHARGED], dtype=float)
    half = n // 2

    def frac(group: str) -> float:
        return sum(seq.count(a) for a in group) / n

    return {
        "PHYS_length": float(n),
        "PHYS_mw": float(analysis.molecular_weight()),
        "PHYS_pI": float(analysis.isoelectric_point()),
        "PHYS_gravy": float(analysis.gravy()),
        "PHYS_aromaticity": float(analysis.aromaticity()),
        "PHYS_instability": float(analysis.instability_index()),
        "PHYS_aliphatic_index": float(
            mole_pct["A"] + 2.9 * mole_pct["V"] + 3.9 * (mole_pct["I"] + mole_pct["L"])
        ),
        "PHYS_shannon_entropy": float(-(probs * np.log2(probs)).sum()),
        "PHYS_net_charge": net_charge,
        "PHYS_charge_per_res": net_charge / n,
        "PHYS_charge_asym": float(charge[:half].sum() - charge[half:].sum()),
        "PHYS_charge_meanpos": float(charged_idx.mean() / n) if charged_idx.size else 0.0,
        "PHYS_frac_hydrophobic": frac(HYDROPHOBIC),
        "PHYS_frac_polar": frac(POLAR),
        "PHYS_frac_charged": frac(CHARGED),
        "PHYS_frac_positive": frac(POSITIVE),
        "PHYS_frac_negative": frac(NEGATIVE),
    }


def describe_peptide(sequence: str) -> dict[str, float]:
    """All 564 descriptors for one peptide, keyed by feature name."""
    seq = "".join(str(sequence).split()).upper()
    if not seq:
        raise ValueError("Empty peptide sequence.")
    invalid = sorted(set(seq) - set(AMINO_ACIDS))
    if invalid:
        raise ValueError(
            f"Unsupported residue(s) in peptide sequence: {invalid}. "
            "Only the 20 standard amino-acid letters are supported."
        )
    analysis = ProteinAnalysis(seq)
    features: dict[str, float] = {
        f"AAC_{a}": seq.count(a) / len(seq) for a in AMINO_ACIDS
    }
    features.update(_ac_block(seq))
    features.update(_ct_block(seq))
    features.update(_ctd_block(seq))
    features.update(_ssp_block(seq, analysis))
    features.update(_phys_block(seq, analysis))
    return features


def peptide_matrix(sequences, feature_names, dtype=np.float32) -> np.ndarray:
    """Descriptor matrix for `sequences`, with columns in `feature_names` order."""
    rows = [describe_peptide(s) for s in sequences]
    missing = [n for n in feature_names if n not in rows[0]]
    if missing:
        raise RuntimeError(f"Descriptor set is missing expected columns: {missing[:5]}")
    return np.asarray(
        [[r[n] for n in feature_names] for r in rows], dtype=dtype
    )
