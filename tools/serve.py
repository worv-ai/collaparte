"""Serve a trained policy (train env python) on a loopback port, for `scripts/evaluate.py --policy remote:PORT` or
`fermata.vla_eval.FermataServer(policy="remote:PORT")`.

    serve.py pi05    CHECKPOINT TOKENIZER PORT [--rtc] [--pad 16]
    serve.py dp      CHECKPOINT TEXT_CACHE PORT
    serve.py fastwam RUN_DIR WEIGHTS TEXT_CACHE PORT     (FastWAM source on PYTHONPATH, DIFFSYNTH_MODEL_BASE_PATH set; README)
    serve.py vpp2    RUN_DIR WEIGHTS TEXT_CACHE PORT     (VPP2 + FastWAM sources on PYTHONPATH; README)

RUN_DIR is a released or trained run (config.yaml, statistics.json); --rtc swaps the pi0.5 flow sampler for
fermata.policies.rtc.RTCSampler.
"""
import sys

from fermata.remote import serve


class Padded:
    """bf16 inference is batch-size dependent (1e-3..6e-3 on the chunk). The recorded pi0.5 runs served batches of 16, so
    --pad 16 evaluates each query as 16 copies and returns element 0 (the same chunk as those servers for the same observation)."""

    def __init__(self, inner, n):
        self.inner, self.n = inner, n

    def reset(self, episode_id=None):
        getattr(self.inner, "reset", lambda *_: None)(episode_id)

    def predict(self, obs):
        return self.inner.predict_batch([obs] * self.n)[0]


kind, args = sys.argv[1], [a for a in sys.argv[2:] if not a.startswith("--")]
if kind == "pi05":
    from fermata.policies.pi05 import Pi05Policy
    from fermata.policies.rtc import RTCSampler

    checkpoint, tokenizer, port = args[0], args[1], args[2]
    policy = Pi05Policy(checkpoint, tokenizer, sampler=RTCSampler() if "--rtc" in sys.argv else None)
    if "--pad" in sys.argv:
        policy = Padded(policy, int(sys.argv[sys.argv.index("--pad") + 1]))
elif kind == "dp":
    from fermata.policies.dp import DPPolicy

    policy, port = DPPolicy(args[0], args[1]), args[2]
elif kind == "fastwam":
    from fermata.policies.fastwam import FastWAMPolicy

    policy, port = FastWAMPolicy(args[0], args[1], args[2]), args[3]
elif kind == "vpp2":
    from fermata.policies.vpp2 import VPP2Policy

    policy, port = VPP2Policy(args[0], args[1], args[2]), args[3]
else:
    raise SystemExit(__doc__)
print("ready", flush=True)
serve(policy, int(port))
