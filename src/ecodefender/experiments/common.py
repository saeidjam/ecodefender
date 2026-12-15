from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Dict

import numpy as np
import pandas as pd
import yaml

from ..autoencoder import AEConfig
from ..data import read_raw


def load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def experiment_config(path: str) -> Dict:
    cfg = load_yaml(path)
    base = os.path.dirname(os.path.abspath(path))
    cfg["datasets"] = {name: load_yaml(os.path.join(base, p)) for name, p in cfg["datasets"].items()}
    return cfg


def ae_config(cfg: Dict) -> AEConfig:
    a = cfg.get("autoencoder", {})
    return AEConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in a.items()})


_RAW_CACHE: Dict[str, pd.DataFrame] = {}


def raw_dataset(name: str, dcfg: Dict, data_root: str) -> pd.DataFrame:
    if name not in _RAW_CACHE:
        _RAW_CACHE[name] = read_raw(dcfg, os.path.join(data_root, dcfg.get("subdir", name)))
    return _RAW_CACHE[name]


def out_dir(*parts: str) -> str:
    p = os.path.join(*parts)
    os.makedirs(p, exist_ok=True)
    return p


def save_json(obj, path: str) -> None:
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if hasattr(o, "__dataclass_fields__"):
            return asdict(o)
        return str(o)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, default=conv)
