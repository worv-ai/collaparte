"""Reviewed task language of the 11 tasks (``configs/collect/text_profile.json``): episode goal and per-stage LEFT instruction."""
import json
from functools import cache
from pathlib import Path

VERSION = "variational-native11-text-v1"


@cache
def _tasks():
    return json.loads((Path(__file__).parents[1] / "configs/collect/text_profile.json").read_text())["tasks"]


def goal(task):
    return _tasks()[task]["main"]["goal"]


def instruction(task, stage, obj=None):
    """The reviewed text of LEFT's ``stage`` (``obj`` selects an object-specific row, else the object-free row)."""
    rows = [r for r in _tasks()[task]["main"]["subgoals"] if r["arm"] == "left" and r["step_id"] == stage]
    match = [r for r in rows if r["object"] == obj] or [r for r in rows if r["object"] is None]
    if not match:
        raise ValueError(f"No reviewed subgoal for {task}/{stage}/{obj}")
    return match[0]["text"].strip().lower()
