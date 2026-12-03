"""``collect.Family`` for the Fabrica prefix tasks: ``source`` is the live both-arm planner (``source.collect_source``) or recorded controls;
``run`` replays the RIGHT partner tape (with the both-arm pause) while ``FixedPrefixLeft`` is LEFT, then samples the physical state every 15 ticks."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from fermata import text
from fermata.collect import Episode, IneligibleScene, Source, episode_id
from fermata.experts import mug
from fermata.sim.scene import make_env, setup_from_tape
from fermata.sim.success import Scorer
from fermata.sim.tape import Tape
from fermata.tasks import spec

from . import run as prefix_run
from .left import FixedPrefixLeft
from .planner_patch import make_planned_env
from .source import collect_source

# RIGHT stage whose start (+1 tick) is the pause anchor of every Fabrica scene (per-task data, not control flow)
ANCHOR_STAGE = {"fabrica_beam": "insert_part1", "fabrica_stool": "grasp_2", "fabrica_plumbers_block": "grasp_base2"}
PROFILE = "prefix-assets-main-v1"
# LEFT teacher per (task, condition): "fixed" = the plain fixed-left-prefix replay on a plain scene, "insertion" = the same replay with the native
# local-alignment insertion at the checkpoint on the planned scene (only plumbers' block has one). Per-seed exceptions of a corpus are data:
# the family config entry ``teachers`` ({task: {"clean": mode, "pause": mode, "overrides": {seed: mode}}}) is merged over this table.
TEACHER = {"fabrica_plumbers_block": {"clean": "fixed", "pause": "insertion", "overrides": {}}}
# partner exit signal recorded per frame (``run.partner_signals``): the part RIGHT supports, or the mates it must have seated
PARTNER = {"fabrica_stool": ("support", "2"), "fabrica_plumbers_block": ("support", "2"), "fabrica_beam": ("mates", ("6|3", "3|1"))}


class FabricaFamily:
    """``exports``: directory with one scene export per ``<task>/<seed>`` (the evaluation scene: tape meta with layout and grip facts);
    ``controls``: optional ``<task>/<seed>/controls.npz|json|result.json`` of recorded sources (else the planner runs live)."""

    def __init__(self, exports, workdir, *, controls=None, physics_only=True, teachers=None):
        self.exports, self.workdir, self.controls, self.physics_only = Path(exports), Path(workdir), controls, physics_only
        self.teachers = {task: {**TEACHER.get(task, {}), **(teachers or {}).get(task, {})} for task in {*TEACHER, *(teachers or {})}}

    def teacher(self, task, seed, pause):
        """"fixed" or "insertion": the per-seed override, else the (task, condition) default."""
        row = self.teachers.get(task, {})
        return row.get("overrides", {}).get(str(seed)) or row.get("pause" if pause else "clean", "fixed")

    def _tape(self, task, seed):
        eid = f"{task}__clean__s{seed:06d}__e000"
        return Tape.load(self.exports / task / str(seed), eid, verify=False)

    def _setup(self, task, tape, goal):
        setup = setup_from_tape(tape.meta, goal)
        setup["assembly"]["assembly_asset_profile"] = PROFILE
        return setup

    def source(self, task, seed, split):
        tape = self._tape(task, seed)
        if self.controls:
            folder = Path(self.controls) / task / str(seed)
            result = json.loads((folder / "result.json").read_text())
        else:
            folder = self.workdir / f"source-{task}-s{seed}"
            result = collect_source(task, seed, self._setup(task, tape, "full"), folder)
        if not result.get("success"):
            raise IneligibleScene(f"{task} seed {seed}: the source planner did not succeed")
        events = result["expert_events"]
        if isinstance(events, str):
            events = json.loads(Path(events).read_text())
        stage = next(e for e in events if e["arm"] == "right" and e["stage_id"] == ANCHOR_STAGE[task])
        return Source(task, seed, {"anchor_tick": int(stage["start_tick"]) + 1}, payload=(tape, folder / "controls.npz", result))

    def run(self, src, pert):
        task, seed = src.task, src.seed
        tape, controls, result = src.payload
        ts = spec(task)
        pause = pert.seconds if pert.kind == "pause" else 0.0
        if pause:
            tape = tape.with_pause(pert.anchor_tick, pause, mode="both_arms")
        setup = self._setup(task, tape, ts.assembly_goal)
        if self.physics_only:   # the recorded cases are physics-only (pcm off, set before scene creation); frames are rendered afterwards
            import sapien

            cfg = sapien.physx.get_scene_config()
            cfg.enable_pcm = False
            sapien.physx.set_scene_config(cfg)
            setup["assembly"]["assembly_physics_only"] = True
        insertion = self.teacher(task, seed, pause) == "insertion"
        env = make_planned_env(task, seed, setup) if insertion and ts.assembly_variant == "plumbers_block" else make_env(task, seed, setup)
        try:
            from fermata.evaluate import verify_assembly_scene

            verify_assembly_scene(env, tape.meta)
            scorer = Scorer(env, ts)
            env.check_success = scorer
            teacher = FixedPrefixLeft(env, controls, result, **({} if insertion else {"feedback": False}))
            ids, joints = list(env.parts), [j.name for j in env.robot.left_entity.get_active_joints()]
            res = prefix_run.run_prefix(env, tape, teacher, scorer,
                                        action_limit=prefix_run.action_limit(os.environ["FERMATA_ROBOTWIN"], task, pause),
                                        partner=PARTNER.get(task))
        finally:
            env.close_env()
        if not res["success"]:
            raise IneligibleScene(f"{task} seed {seed}: teacher episode ended with {res['termination_reason']}")
        recorder = res.pop("recorder")
        if self.physics_only:
            setup["assembly"]["assembly_physics_only"] = False
            render_env = self._render_env(task, seed, setup)
            try:
                recorder.render(render_env, ids, joints)
            finally:
                render_env.close_env()
        samples = recorder.extras
        eid = episode_id(task, pert.kind, seed)
        labels = [{"episode_id": eid, "frame_index": i, "physics_step": t, "physical_label_valid": True,
                   "gate_label_valid": r["gate_label_valid"], "wait_label": r["wait_label"], "teacher_gate_open": r["teacher_gate_open"],
                   "gate_reason": r["wait_reason"], "gate_label_source": res["left_expert"]["protocol"], "segment_id": r["phase"],
                   "subtask": r["phase"] or "hold", "instruction": text.instruction(task, r["phase"] or "hold", r["phase_part"]),
                   "left_source_tick": r["left_source_tick"], "task": task, "arm": "left", "role_variant": "main",
                   "object": r["phase_part"], "partner": r["partner"], "task_instruction_version": text.VERSION, "contract_version": mug.CONTRACT}
                  for i, (t, r) in enumerate(zip(recorder.ticks, samples, strict=True))]
        labels[-1]["next_action_valid"] = False
        phases = res["left_expert"]["phases"]
        events = [{"arm": "left", "stage_id": p["stage_id"], "object_id": p.get("part"), "start_tick": int(p["start_tick"]),
                   "end_tick": int(phases[i + 1]["start_tick"]) if i + 1 < len(phases) else int(res["phys_steps"]),
                   "physics_hz": 250, "source": "actual new prefix expert phases"} for i, p in enumerate(phases)]
        meta = {"goal": text.goal(task), "role_variant": "main", "wait_frames": sum(r["wait_label"] for r in labels),
                **{k: res[k] for k in ("success", "phys_steps", "action_budget", "termination_reason", "left_expert")}}
        return Episode(task, seed, pert.kind, recorder.leaves(), labels, {k: np.asarray(v) for k, v in tape.data.items()}, meta,
                       [e for e in events if e["end_tick"] > e["start_tick"]])

    @staticmethod
    def _render_env(task, seed, setup):
        """The same scene with a renderer; its settling steps are skipped because every state is restored before rendering."""
        import sapien

        step = sapien.Scene.step
        sapien.Scene.step = lambda self: None
        try:
            return make_env(task, seed, setup)
        finally:
            sapien.Scene.step = step
