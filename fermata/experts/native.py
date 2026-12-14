"""Native-family collection (7 upstream RoboTwin tasks): the reactive LEFT teacher over a recorded RIGHT tape, labels and dataset sink.

The collector in ``fermata.experts.native_w2`` is driven through its command line (``captions.main``).
"""
from __future__ import annotations

import os
import sys


def run(argv: list[str], env: dict | None = None, engine: float | None = None, corpus: str | None = None) -> None:
    """Run the collector in-process (inside the simulator environment: needs RoboTwin, ``FERMATA_ROBOTWIN`` pointing at it).

    ``engine``: GJK threshold the source was recorded with (``sim.physics``); default ``collection_engine(corpus)``: STOCK unless the
    corpus (e.g. ``native7-base``) is listed as corrected in ``configs/collect/engine_table.json``. The launcher must provide that
    engine; it is checked before collecting."""
    from fermata.sim import physics

    os.environ.update(env or {})
    if engine is None:
        engine = physics.collection_engine(corpus)
    physics.require_engine(engine)
    from fermata.experts.native_w2 import captions

    sys.argv = ["captions", *argv]
    captions.main()



def collector_argv(spec, row: dict, manifest: dict, common: dict, out: str, *, pert=None) -> tuple[list[str], dict]:
    """The collector's command line + environment for one scene and perturbation (no per-task branches: task facts come from
    ``TaskSpec`` and the source's own manifest).

    ``row``: scene registry row (task, split, source_scene_seed, reference_root, C_region, B_pause_seconds, candidate_seed_registry);
    ``manifest``: the reference corpus manifest.json (embodiment, pause protocol, role filters, expert environment);
    ``pert``: ``collect.Perturbation`` (clean | pause with seconds or a C ``sampling`` request)."""
    import json
    from pathlib import Path

    kind = getattr(pert, "kind", "clean")
    seed = row.get("scene_seed", row["source_scene_seed"])
    argv = ["--in-container", "--output", out, "--task", spec.name, "--pause-fraction", "0.35", "--target-scenes", "1",
            "--candidate-start", str(seed), "--candidate-count", "1", "--pause-offset", "0", "--split", row["split"],
            "--workers", "1", "--threads", "2", "--pause-protocol", manifest["pause_protocol"],
            "--pause-seed", str(manifest.get("pause_seed", 20261022)),
            "--candidate-seed-registry", str(row["candidate_seed_registry"]), "--dependency-kind", "T_pause",
            "--dependency-episode-index", "100", "--task-instruction-version", common["text_profile"], "--no-label-video"]
    if kind == "pause" and getattr(pert, "sampling", None) is None:
        argv += ["--pause-seconds", str(int(pert.seconds)) if float(pert.seconds).is_integer() else str(pert.seconds)]
    for key in ("role_filter", "object_side_signature"):
        argv += ["--" + key.replace("_", "-"), manifest.get(key, "any")]
    if manifest.get("require_bilateral_layout"):
        argv += ["--require-bilateral-layout"]
    argv += ["--camera-mode", "ego", "--embodiment", manifest["embodiment"]]
    if manifest.get("embodiment_dir"):  # released manifests name the asset folder; FERMATA_ASSETS holds it
        argv += ["--embodiment-dir", str(Path(os.environ.get("FERMATA_ASSETS", "")) / manifest["embodiment_dir"])
                 if not Path(manifest["embodiment_dir"]).is_absolute() else manifest["embodiment_dir"]]
    if spec.lift_level:
        argv += ["--lift-level-profile", common["lift_profile"]]
    if kind == "pause":
        argv += ["--reference-root", row["reference_root"]]
        if getattr(pert, "sampling", None) is not None:   # C: log-uniform pause sampled from the scene's own record
            request = {"region": row["C_region"], "source_manifest": str(Path(row["reference_root"]) / "manifest.json"),
                       "common_version": common["id"], "salt": pert.sampling.get("salt", 42), "draw": pert.sampling.get("draw", 0)}
            argv += ["--variational-pause-request", json.dumps(request, separators=(",", ":"))]
    elif row.get("reference_root") and getattr(pert, "reuse_reference", False):
        argv += ["--reference-root", row["reference_root"]]
    argv += ["--fixed-candidates", "--lazy-planner"]
    argv += ["--delayed-only"] if kind == "pause" else ["--clean-only"]
    env = {k: str(v) for k, v in manifest.get("expert_environment", {}).items()}
    env.update(W2_ROLE_VARIANT="main", W2_PLANNER="curobo", OMP_NUM_THREADS="2")
    return argv, env


class GateRecorder:
    """Records the W2 dependency-gate predicates of the reactive pass (the partner exit signals of ``data.events.GATES``).

    The collector's gates (``strategy._gates``: partner object relation, opening, target region or reference pose, arm clearance)
    exist only while it runs, so the adapter wraps the collector's env factory and ``_arm_ego`` (``native_w2`` itself stays untouched):
    after every 15th physics tick of the env the strategy was armed on, each gate's predicate is evaluated on the same physical state
    as the observation (armed by an earlier same-object partner contact AND the current RIGHT relation/opening AND the object at its
    region or reference AND the RIGHT arm clear). ``states[tick] = [predicate per gate]``."""

    def __init__(self):
        self.states, self.env, self.strategy, self.ctx, self.n, self.acquired = {}, None, None, None, 0, set()

    def __enter__(self):
        from fermata.experts.native_w2 import env_boot, runner

        recorder, make_env, arm = self, env_boot.make_env, runner._arm_ego

        class Tick:
            def __init__(self, scene):
                self.scene = scene

            def __getattr__(self, name):
                return getattr(self.scene, name)

            def step(self):
                result = self.scene.step()
                recorder.n += 1
                recorder.record()
                return result

        def wrapped_make_env(*args, **kwargs):
            env, settings = make_env(*args, **kwargs)
            recorder.env, recorder.n, recorder.strategy = env, 0, None
            env.scene = Tick(env.scene)
            return env, settings

        def wrapped_arm(ego, ctx, *args, **kwargs):
            value = arm(ego, ctx, *args, **kwargs)
            recorder.strategy, recorder.ctx, recorder.acquired = getattr(ego, "_strategy", ego), ctx, set()
            recorder.record()
            return value

        self.restore = [(env_boot, "make_env", make_env), (runner, "_arm_ego", arm)]
        env_boot.make_env, runner._arm_ego = wrapped_make_env, wrapped_arm
        return self

    def __exit__(self, *exc):
        for module, name, value in self.restore:
            setattr(module, name, value)

    def record(self):
        import copy

        import numpy as np

        from fermata.experts.native_w2 import runner
        from fermata.experts.native_w2.ego_expert import gate_members

        tick, strategy, ctx = self.n, self.strategy, self.ctx
        if strategy is None or not hasattr(strategy, "_gates") or tick % 15 or tick in self.states:   # force-gated tasks have no W2 gates
            return
        observed = runner.assemble_obs(self.env, ctx, tick)
        touch = set(observed["partner_touch_objs"])
        self.acquired |= touch
        predicates = []
        for g in strategy._gates:
            members = gate_members(g)
            armed = all(x in self.acquired for x, _ in members)
            physical = all((x in touch) == (g.rel == "touch") for x, _ in members)
            if g.rel == "clear" and g.open_min is not None:
                reading = observed.get("partner_aperture") if g.open_channel == "aperture" else float(observed["right_qpos"][-1])
                physical = physical and reading is not None and float(reading) >= float(g.open_min)
            if not g.custody:
                for x, xref in members:
                    pos = np.asarray(observed["object_poses"][x, :3])
                    physical = physical and g.target_region is None and float(np.linalg.norm(pos - np.asarray(xref))) <= float(
                        strategy.cfg.eps_deviation)
            probe = copy.copy(strategy)
            probe._t, probe._clear_pn, probe._clear_memo = tick, (-1, None), (None, (False, None, "missing"))
            clearance = probe._gate_clear.get(int(g.b)) if probe._gate_clear else None
            clear_ok = True if clearance is None or clearance.vacuous else bool(probe._read_clear(observed, clearance)[0])
            predicates.append(bool(armed and physical and clear_ok))
        self.states[tick] = predicates


class NativeFamily:
    """``collect.Family`` for the native tasks: ``source`` reads the registry row and reference manifest, ``run`` executes the collector
    for one perturbation and returns the episode (labels, dataset arrays, the replayed partner stream)."""

    def __init__(self, registry: dict, common: dict, workdir, *, corpus: str | None = None, engine: float | None = None):
        self.registry, self.common, self.workdir, self.corpus, self.engine = registry, common, workdir, corpus, engine

    def perturbation(self, src, seed, kind, seconds):
        """B: the fixed pause; C (no seconds): the collector samples the log-uniform pause from the scene's own record."""
        from fermata.collect import Perturbation

        if seconds:
            return Perturbation("pause", float(seconds))
        return Perturbation("pause", 0.0, sampling={"salt": 42, "draw": 0})

    def source(self, task, seed, split):
        import json
        from pathlib import Path

        from fermata.collect import Source

        row = {**self.registry[(task, seed)], "split": split}
        manifest = json.loads((Path(row["reference_root"]) / "manifest.json").read_text())
        return Source(task, seed, {"row": row, "manifest": manifest})

    def run(self, src, pert):
        from pathlib import Path

        from fermata.tasks import spec

        out = Path(self.workdir) / f"{src.task}-s{src.seed}-{pert.kind}-{getattr(pert, 'seconds', 0)}"
        argv, env = collector_argv(spec(src.task), src.meta["row"], src.meta["manifest"], self.common, str(out), pert=pert)
        corpus = self.corpus.get(src.task) if isinstance(self.corpus, dict) else self.corpus  # per-task engine of the paper corpora
        with GateRecorder() as gates:
            run(argv, env, engine=self.engine, corpus=corpus)
        return read_output(out, src.task, src.seed, pert.kind, gates.states)


def read_output(out, task, seed, kind, gates=None):
    """The collector's output directory -> ``Episode`` (summary record, labels, expert events, HDF5 leaves, replayed partner stream)."""
    import json
    from pathlib import Path

    import h5py
    import numpy as np

    from fermata.collect import Episode, IneligibleScene

    out = Path(out)
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {"episodes": []}
    if not summary["episodes"]:   # the collector rejected the scene (role/layout preflight, failed expert): no episode written
        raise IneligibleScene(f"{task} seed {seed}: collector wrote no episode ({kind})")
    record = summary["episodes"][0]   # the collector's own episode record = the episode metadata
    labels = [json.loads(line) for line in (out / record["labels"]).read_text().splitlines()]
    subgoals = json.loads((out / record["expert_subgoals"]).read_text()) if record.get("expert_subgoals") else []
    for row in labels:   # partner exit signals recorded with the run (``GateRecorder``)
        if gates and row["physics_step"] in gates:
            row["partner"] = {f"gate{k}": p for k, p in enumerate(gates[row["physics_step"]])}
    frames = {}   # the collector's HDF5 leaves (JPEG-encoded RGB, joint_action, endpose, camera parameters) verbatim
    with h5py.File(out / record["hdf5"]) as f:
        f.visititems(lambda key, d: frames.__setitem__(key, d[()]) if isinstance(d, h5py.Dataset) else None)
    reactive = np.load(next((out / record["hdf5"]).parents[2].glob("traj/*_reactive.npz")), allow_pickle=True)
    tape = {k: reactive[k] for k in ("right_stream", "right_grip_stream", "right_stream_vel", "right_tape_phi")}
    return Episode(task, seed, kind, frames, labels, tape, record, subgoals)


def register(registry: dict, common: dict, workdir, **kw) -> NativeFamily:
    """Install the native strategy into the single collection loop (``fermata.collect.collect`` looks it up by ``TaskSpec.family``)."""
    from fermata import collect

    family = NativeFamily(registry, common, workdir, **kw)
    collect.register("native", family)
    return family


def registry_from_seed_registry(path) -> dict:
    """``{(task, seed): row}`` from a released ``seed-registry.json``: the source scene and its A candidates (clean scenes carry ``scene_seed``)."""
    import json
    from pathlib import Path

    reg, out = json.loads(Path(path).read_text()), {}
    for row in reg["rows"]:
        row = dict(row, candidate_seed_registry=str(path))
        if row.get("reference_root"):  # released registries hold reference roots relative to themselves
            row["reference_root"] = str(Path(path).parent / row["reference_root"])
        out[(row["task"], int(row["source_scene_seed"]))] = row
        for c in row.get("new_A_scene_candidates", ()):
            out[(row["task"], int(c))] = dict(row, scene_seed=int(c))
    return out
