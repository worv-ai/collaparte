"""Pinned PhysX GJK coefficient: a per-tape property of the simulator library, never a task default.

The evaluation runs on a SAPIEN build whose GJK triangle threshold is ``CORRECTED`` (2**-46); the stock build uses
``STOCK`` (2**-23). The library is selected outside Python (for example by bind-mounting the corrected build over the stock one) and announced to the
process through two environment variables; ``verify_loaded`` then proves from ``/proc/self/maps`` and the library bytes
that the announced build is the one running, before any episode starts.
"""
from __future__ import annotations

import hashlib
import os
import struct
from functools import lru_cache
from pathlib import Path

STOCK = 2.0**-23
CORRECTED = 2.0**-46
VARIANTS = {
    STOCK: ("sapien3b1-physx531-stock", "2941d67f23a0955d80f5808d47aa9b65d4a9d974626183c3c6b42d77794a099d"),
    CORRECTED: ("sapien3b1-physx531-gjk2m46-v1", "fa9514bdb4762786334136ac4212d979c45cf51e2fa6c5ed832aa58fcd9b8cbd"),
}


def library_path() -> Path:
    """The announced library, else the one of the installed SAPIEN wheel (``site-packages/sapien.libs/libsapien.so``)."""
    if os.environ.get("LEFTRIGHT_SAPIEN_LIBRARY"):
        return Path(os.environ["LEFTRIGHT_SAPIEN_LIBRARY"])
    import importlib.util

    return Path(importlib.util.find_spec("sapien").origin).parents[1] / "sapien.libs/libsapien.so"


def collection_engine(corpus=None, meta=None) -> float:
    """GJK threshold a COLLECTION source is recorded with: an explicit ``meta['physics_engine']`` wins, then the table in
    ``configs/collect/engine_table.json`` (corrected only where recorded data proves it: the repacked ``native7-base`` corpus and the
    Mug Main recipe), otherwise STOCK (what the paper's native7 A/B collections actually ran)."""
    import json

    meta = meta or {}
    if meta.get("physics_engine"):
        return meta["physics_engine"]["gjk_triangle_threshold"]
    table = json.loads((Path(__file__).parents[2] / "configs/collect/engine_table.json").read_text())
    recipe = (meta.get("task_setup") or {}).get("recipe_sha256")
    for key, group in ((corpus, "corpora"), (recipe, "recipes")):
        if key in table[group]:
            return CORRECTED if table[group][key] == "corrected" else STOCK
    return STOCK


def require_engine(threshold) -> dict:
    """Before collecting: the process must run the requested engine (the library is chosen by the launcher, not in Python)."""
    if threshold == CORRECTED:
        return verify_loaded(CORRECTED)
    if os.environ.get("LEFTRIGHT_GJK_TRIANGLE_THRESHOLD") not in (None, "", repr(STOCK)):
        raise RuntimeError("stock engine requested but a corrected engine is announced: launch without the engine overlay")
    return {"gjk_triangle_threshold": STOCK, "protocol": VARIANTS[STOCK][0], "announced": False}


def selection(threshold) -> dict:
    if type(threshold) not in (int, float) or threshold not in VARIANTS:
        raise ValueError(f"gjk_triangle_threshold must be stock {STOCK!r} or corrected {CORRECTED!r}")
    protocol, sha256 = VARIANTS[threshold]
    return {"protocol": protocol, "gjk_triangle_threshold": threshold, "library_sha256": sha256}


@lru_cache(maxsize=2)
def verify_loaded(threshold) -> dict:
    """Run in the simulator after SAPIEN loads: the announced engine must be the mapped, byte-exact library."""
    import sapien  # noqa: F401  (the library must be mapped before it can be verified)

    expected = selection(threshold)
    if os.environ.get("LEFTRIGHT_ENGINE_PROTOCOL") != expected["protocol"]:
        raise RuntimeError("simulator engine protocol differs from the evaluation request")
    if float(os.environ.get("LEFTRIGHT_GJK_TRIANGLE_THRESHOLD", "nan")) != threshold:
        raise RuntimeError("simulator GJK coefficient differs from the evaluation request")
    lib = library_path()
    stat = lib.stat()
    device = (os.major(stat.st_dev), os.minor(stat.st_dev))
    mapped = False
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].endswith("/libsapien.so"):
            mapped |= int(parts[4]) == stat.st_ino and tuple(int(x, 16) for x in parts[3].split(":")) == device
    if not mapped:
        raise RuntimeError("requested SAPIEN library is not the library mapped in this process")
    data = lib.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected["library_sha256"]:
        raise RuntimeError("loaded SAPIEN library differs from the pinned engine hash")
    target = 0x577720 if threshold == CORRECTED else 0x57D900
    if struct.unpack_from("<f", data, target)[0] != threshold:
        raise RuntimeError("loaded GJK coefficient does not match the evaluation request")
    for offset in (0x3E0F07, 0x3EAEC5, 0x43F8B0, 0x43FF79):
        if offset + 8 + struct.unpack_from("<i", data, offset + 4)[0] != target:
            raise RuntimeError("GJK instruction does not load the requested coefficient")
    return {**expected, "mapped_library_verified": True, "threshold_and_loads_verified": True}
