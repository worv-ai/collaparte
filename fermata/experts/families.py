"""Build and register the collection families from one config dict (``scripts/collect.py --config``).

native : ``{"seed_registry": path, "common": path, "corpus": name | {task: name}?}``     (released seed registry + common version; corpus picks the engine)
mug    : ``{"setups": path, "recipe": path?}``                            (``{seed: setup}`` frozen scene setups; recipe default ``configs/collect/mug_recipe.json``)
fabrica: ``{"exports": dir, "controls": dir?, "teachers": {task: {"clean"|"pause"|"overrides": ...}}?}``                           (scene exports ``<task>/<seed>``; recorded sources, else the live planner)
"""
from __future__ import annotations

import json
from pathlib import Path


def register(family: str, config: dict, workdir, base="."):
    """Relative paths in ``config`` are relative to ``base`` (``scripts/collect.py``: the config file's folder)."""
    from fermata import collect

    path = lambda key: config.get(key) and Path(base) / config[key]  # noqa: E731
    if family == "native":
        from . import native

        registry = native.registry_from_seed_registry(path("seed_registry"))
        common = json.loads(path("common").read_text())
        if common.get("lift_profile"):
            common["lift_profile"] = str(path("common").parent / common["lift_profile"])
        return native.register(registry, common, workdir, corpus=config.get("corpus"))
    if family == "mug":
        from .mug_expert.family import MugFamily

        recipe_path = path("recipe") or Path(__file__).parents[2] / "configs/collect/mug_recipe.json"
        impl = MugFamily(json.loads(path("setups").read_text()), json.loads(Path(recipe_path).read_text())["hanging_mug"], workdir)
    elif family == "fabrica":
        from .fabrica.family import FabricaFamily

        impl = FabricaFamily(path("exports"), workdir, controls=path("controls"), teachers=config.get("teachers"))
    else:
        raise ValueError(f"unknown family {family!r}")
    collect.register(family, impl)
    return impl
