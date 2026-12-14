"""``mug.Scoring`` for collection on the evaluation observer (``sim.success``), with contact attributed to an arm over ALL of its links
(arm, gripper, body) as in the collected data, plus the W2 contact scan used for frame signals."""
from __future__ import annotations

from fermata.sim.success import Scorer
from fermata.tasks import spec

from .context import DEFAULT_CFG, build_context, scan_contacts


class SimScoring:
    """One instance = one independent stateful observer (teacher / cooperation tracker / terminal scorer)."""

    def __init__(self, env):
        self.env = env
        self.context = build_context(env, "hanging_mug", dict(DEFAULT_CFG))
        self.scorer = Scorer(env, spec("hanging_mug"), arm_scope="all")

    def observe(self):
        return self.scorer.observe()

    def support(self, native, evidence=None, tick=None):
        return bool(self.scorer.support(bool(native), tick))

    def signals(self):
        contacts = scan_contacts(self.env, self.context)
        out = {}
        for side in ("left", "right"):
            force = contacts[side + "_pinch_force"]
            out[side + "_min_finger_force_N"] = None if force is None else force / 2
            out[side + "_grasp"] = contacts[side + "_pinch_obj"] is True and force is not None and force / 2 >= 0.1
        return out

    def __call__(self, native):
        return self.scorer._physical(bool(native))

    def summary(self):
        return self.scorer.summary()
