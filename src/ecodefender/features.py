from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

FEATURES: List[str] = [
    "pkts_total",
    "bytes_total",
    "duration",
    "pkt_rate",
    "pkts_in",
    "pkts_out",
    "bytes_per_pkt",
    "flags",
]

# Columns that must never reach the detector (shortcut-learning guard).
LEAKY_TOKENS = ("ip", "addr", "port", "time", "stamp", "seq", "id", "label", "attack", "category")


@dataclass
class FeatureMapping:
    pkts_in: str
    pkts_out: str
    bytes_in: str
    bytes_out: str
    duration: str
    flags: str
    label: str
    family: Optional[str] = None
    order: Optional[str] = None
    duration_scale: float = 1.0
    label_benign_values: List[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: Dict) -> "FeatureMapping":
        return cls(**d)


def _encode_flags(col: pd.Series, vocabulary: Optional[Dict[str, int]] = None):
    if pd.api.types.is_numeric_dtype(col):
        return col.fillna(0).astype(float).to_numpy(), vocabulary
    s = col.fillna("").astype(str)
    if vocabulary is None:
        vocabulary = {v: i for i, v in enumerate(sorted(s.unique()))}
    unk = float(len(vocabulary))
    return s.map(lambda v: vocabulary.get(v, unk)).astype(float).to_numpy(), vocabulary


def harmonise(df: pd.DataFrame, m: FeatureMapping,
              flag_vocabulary: Optional[Dict[str, int]] = None):
    """Map a raw dataframe to (X, y, family, order, flag_vocabulary).

    Rates and ratios use a predefined zero-denominator rule (result 0).
    """
    pin = df[m.pkts_in].fillna(0).astype(float).to_numpy()
    pout = df[m.pkts_out].fillna(0).astype(float).to_numpy()
    bin_ = df[m.bytes_in].fillna(0).astype(float).to_numpy()
    bout = df[m.bytes_out].fillna(0).astype(float).to_numpy()
    dur = df[m.duration].fillna(0).astype(float).to_numpy() * m.duration_scale
    pkts = pin + pout
    byts = bin_ + bout
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(dur > 0, pkts / dur, 0.0)
        bpp = np.where(pkts > 0, byts / pkts, 0.0)
    flags, vocab = _encode_flags(df[m.flags], flag_vocabulary)
    X = np.column_stack([pkts, byts, dur, rate, pin, pout, bpp, flags]).astype(np.float64)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    raw_label = df[m.label]
    if m.label_benign_values:
        y = (~raw_label.astype(str).isin(m.label_benign_values)).astype(int).to_numpy()
    else:
        y = raw_label.astype(int).to_numpy()
    family = df[m.family].astype(str).to_numpy() if m.family else np.where(y == 1, "attack", "benign")
    order = df[m.order].to_numpy() if m.order else np.arange(len(df))
    return X, y, family, order, vocab


def assert_no_leakage(columns: List[str]) -> None:
    """Raise if any detector input column name looks like an identifier."""
    bad = [c for c in columns if any(t in c.lower() for t in LEAKY_TOKENS)
           and c not in FEATURES]
    if bad:
        raise ValueError(f"Leakage-prone columns in detector input: {bad}")
