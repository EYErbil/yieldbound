"""Config loading + deterministic seed derivation."""
import hashlib
import json
import pathlib

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_config(path):
    path = pathlib.Path(path)
    if not path.is_absolute():
        path = ROOT / path
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["_path"] = str(path.relative_to(ROOT))
    cfg["_hash"] = config_hash(cfg)
    return cfg


def config_hash(cfg):
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()[:12]


def derive_rng(master_seed, *tags):
    """Independent, reproducible RNG stream for any tuple of tags."""
    h = hashlib.sha256(json.dumps([master_seed, *map(str, tags)]).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def source_hash(paths):
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(pathlib.Path(p).read_bytes())
    return h.hexdigest()[:12]
