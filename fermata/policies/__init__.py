"""Policy families (pi05, dp, fastwam, vpp2): train + serve over the shared Epishelf dataset.

Serving contract used by `fermata.evaluate`: every family exposes a `Policy` -- `predict(obs) -> (32, 7)` absolute
LEFT7 targets (6 joints + gripper) for one observation:

    obs = {"images": {"head": HxWx3 uint8 RGB, "wrist_left": HxWx3 uint8 RGB},
           "state": (7,) left joints + gripper, "prompt": str full-task text, "step": int control step}

`step` seeds the sampling noise, so one (obs, step) pair always gives the same chunk. The execution rules
(prefix re-planning / fixed K / TE / RTC) live in `fermata.execution` and only decide how much of a chunk runs; RTC
additionally needs to replace the flow sampler, which pi05 exposes as `Pi05Policy.sampler(policy, batch, noise)`.
"""

import numpy as np

HORIZON = 32


class Policy:
    """Interface only; see module docstring."""

    horizon = HORIZON

    def reset(self, episode_id=None):
        """Forget per-episode state (none of the paper's policies keeps any)."""

    def predict(self, obs) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError
