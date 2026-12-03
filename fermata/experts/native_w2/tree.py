"""Pickle-free storage of the native reference records (nested dict / list / tuple / numpy data): one .npz whose ``__tree__`` entry
is the JSON skeleton and whose other entries are the arrays. Read with ``allow_pickle=False``, so a downloaded record cannot run code."""
from __future__ import annotations

import json

import numpy as np


def save_tree(path, obj):
    arrays = {}

    def enc(v):
        if isinstance(v, np.ndarray):
            if v.dtype == object:
                raise TypeError("object arrays are not storable")
            key = f"a{len(arrays)}"
            arrays[key] = v
            return {"__nd__": key}
        if isinstance(v, np.generic):
            return {"__np__": v.dtype.str, "v": v.item()}
        if isinstance(v, dict):
            if not all(isinstance(k, str) for k in v):
                raise TypeError("only str dict keys are storable")
            return {"__dict__": {k: enc(x) for k, x in v.items()}}
        if isinstance(v, tuple):
            return {"__tuple__": [enc(x) for x in v]}
        if isinstance(v, list):
            return [enc(x) for x in v]
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        raise TypeError(f"not storable: {type(v).__name__}")

    tree = json.dumps(enc(obj), allow_nan=True)
    np.savez_compressed(path, __tree__=np.frombuffer(tree.encode(), np.uint8), **arrays)


def load_tree(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}

    def dec(v):
        if isinstance(v, list):
            return [dec(x) for x in v]
        if isinstance(v, dict):
            if "__nd__" in v:
                return arrays[v["__nd__"]]
            if "__np__" in v:
                return np.dtype(v["__np__"]).type(v["v"])
            if "__tuple__" in v:
                return tuple(dec(x) for x in v["__tuple__"])
            return {k: dec(x) for k, x in v["__dict__"].items()}
        return v

    return dec(json.loads(arrays.pop("__tree__").tobytes().decode()))
