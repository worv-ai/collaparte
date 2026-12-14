"""``collect.Family`` for hanging_mug: ``source`` runs the YAM expert (both arms, live mplib planning) on the frozen scene and records the
250 Hz controls; ``run`` replays them as the RIGHT partner with the reactive LEFT teacher (``fermata.experts.mug``), clean or with a both-arm pause."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from fermata import text
from fermata.collect import Episode, IneligibleScene, Source, episode_id
from fermata.experts import mug
from fermata.sim.record import Recorder

from .scoring import SimScoring
from .source import build_env, collect_source


class MugFamily:
    """``setups``: ``{seed: setup}`` (``{"embodiment", "embodiment_dir", "mug": task_setup}``, the frozen per-seed scene);
    ``recipe``: the expert recipe (``configs/collect/mug_recipe.json``, key ``hanging_mug``)."""

    def __init__(self, setups: dict, recipe: dict, workdir):
        self.setups, self.recipe, self.workdir = {int(k): v for k, v in setups.items()}, recipe, Path(workdir)

    def source(self, task, seed, split):
        out = self.workdir / f"source-s{seed}"
        made = collect_source(seed, self.setups[seed], self.recipe, out)
        if not made["success"]:
            raise IneligibleScene(f"{task} seed {seed}: the source expert did not succeed")
        source = mug.Source(out)
        return Source(task, seed, {"anchor_tick": source.start("right", "withdraw")}, payload=source)

    def run(self, src, pert):
        seed, source = src.seed, src.payload
        anchor = pert.anchor_tick if pert.kind == "pause" else None
        env = build_env(seed, self.setups[seed], self.recipe, render=True)
        try:
            recorder = Recorder(env)
            res = mug.run_episode(env, source, lambda: SimScoring(env), anchor=anchor,
                                  seconds=pert.seconds if pert.kind == "pause" else 0.0, recorder=recorder)
        except RuntimeError as err:   # e.g. "Mug dependency gate did not open": the teacher never got its observed dependency
            raise IneligibleScene(f"{src.task} seed {seed}: {err}") from err
        finally:
            env.close_env()
        if not res["success"]:
            raise IneligibleScene(f"{src.task} seed {seed}: teacher episode did not succeed")
        teacher, c = res["teacher"], res["controls"]
        labels, events = mug.episode_labels(res, teacher, episode_id(src.task, pert.kind, seed))
        right = teacher.right   # the RIGHT drive commands as replayed (pause / warp included)
        return Episode(src.task, seed, pert.kind, recorder.leaves(), labels,
                       {k: np.asarray(c[k])[:, right] for k in ("targets", "velocities", "efforts")},
                       {"goal": text.goal(src.task), "role_variant": "main", "teacher": teacher.sampling,
                        "cooperation": res["cooperation"], "ticks": res["ticks"]}, events)
