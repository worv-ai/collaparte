"""Partner exit / ego departure events of an episode -> the timing sidecar that drives held-pose targets (M1).

For every partner checkpoint the sidecar records two RGB-frame coordinates of the original episode:
  e_frame    first observation where the partner's exit predicate holds (e.g. its fingers press the shared object);
  d_proxy    first observation at/after the independently recorded command stage tick where the saved LEFT7 proprio
             departs from the held pose (strict > 1e-6 on any joint or the gripper, audit-047 proxy).
The ego waits in [arrival, d); held-pose targets (dataset.held_pose_targets) supervise q[d_proxy - 1] inside that wait.

Exit predicates need simulator-privileged state; the recorder writes it into every frame's label row and ``GATES`` says per task which
signal and threshold define the partner exit and which LEFT stage is the dependent command.
"""

import bisect
import json
from pathlib import Path

import numpy as np

# Per task, the partner checkpoints in order: (dependent LEFT command, per-frame exit signal of the PARTNER read from the label row
# (dotted = nested key), threshold). The dependent command is the first frame of a LEFT stage (``"lift"``), of a label field value
# (``"teacher_segment:lift"``) or the first frame after the k-th LEFT ``wait`` run (``"after_wait"``). The exit predicate is ``signal >= threshold`` (booleans
# count as 0/1). Signals are written by the recorder: native labels carry ``right_min_finger_force_N``; mug and fabrica rows carry
# ``partner`` (teacher gate state, fingertip force on the support part, the W2 dependency-gate predicates of the native adapter).
GATES = {
    "lift_pot": [("lift", "right_min_finger_force_N", 0.01)],
    "handover_block": [("release_block", "right_min_finger_force_N", 7.5)],
    "handover_mic": [("release_microphone", "right_min_finger_force_N", 7.5)],
    "hanging_mug": [("receive_mug", "partner.mug_presented", 1), ("carry_mug", "partner.withdraw_measured", 1)],
    "fabrica_stool": [("approach_part1", "partner.support_min_finger_force_N", 0.01)],
    "fabrica_plumbers_block": [("approach_tube0", "partner.support_min_finger_force_N", 0.01)],
    "fabrica_beam": [("release_support_part6", "partner.mates_aligned", 1)],
    "grab_roller": [("teacher_segment:lift", "right_min_finger_force_N", 0.01)],
    "stack_blocks_three": [("after_wait", "partner.gate0", 1)],
    "place_object_basket": [("after_wait", "partner.gate0", 1)],
    "put_bottles_dustbin": [("after_wait", f"partner.gate{k}", 1) for k in range(4)],
}
DEPARTURE_EPS = 1e-6


def wait_ends(labels):
    """Physics step of the first frame after each run of LEFT ``wait`` frames."""
    return [b["physics_step"] for a, b in zip(labels, labels[1:]) if a["subtask"] == "wait" != b["subtask"]]


def checkpoints(task, labels):
    """[{checkpoint_id, gate_index, command_stage_tick}]: the dependent LEFT command of each gate that has an exit signal, in order."""
    out, start, waits = [], -1, wait_ends(labels)
    for index, (stage, *_) in enumerate(GATES.get(task, ())):
        if stage == "after_wait":
            tick = next((t for t in waits if t > start), None)
        else:
            field, _, value = stage.rpartition(":")
            tick = next((r["physics_step"] for r in labels if r.get(field or "subtask") == value and r["physics_step"] > start), None)
        if tick is None or all(exit_true(task, r, index) is None for r in labels):
            continue
        out.append({"checkpoint_id": f"{task}:{stage}:{index}", "gate_index": index, "command_stage_tick": tick})
        start = tick
    return out


def exit_true(task, frame, gate=0):
    """Exit predicate of one captured frame (None = the signal was not recorded for it)."""
    _, key, threshold = GATES[task][gate]
    value = frame
    for part in key.split("."):
        value = None if value is None else value.get(part)
    return None if value is None else bool(value >= threshold)


def first_exit(task, frames, start_step=-np.inf, end_step=np.inf, gate=0):
    """First frame with a true exit predicate inside [start_step, end_step] (physics steps) -> (frame, stable_frame).

    stable_frame is the first frame of the first run of 3 consecutive true observations (None if there is none).
    A frame with an unknown predicate resets the stable run; `frames` are in physics-step order.
    """
    frames = [f for f in frames if start_step <= f["physics_step"] <= end_step]
    first, run, stable, previous = None, [], None, None
    for frame in frames:
        if previous is not None and frame["frame_index"] != previous + 1:
            run = []
        previous = frame["frame_index"]
        value = exit_true(task, frame, gate)
        if value:
            first = first or frame
            run.append(frame)
            if len(run) == 3 and stable is None:
                stable = run[0]
        else:
            run = []
    return first, stable


def departure_frame(ticks, q, stage_tick, eps=DEPARTURE_EPS):
    """First observation index >= stage_tick's frame whose LEFT7 proprio differs from the frame before it began.

    Baseline = the observation just before the stage tick; None if the pose never departs in the record.
    """
    ci = bisect.bisect_left(list(ticks), stage_tick)
    base = q[max(0, ci - 1), :7]
    for i in range(ci, len(q)):
        if np.max(np.abs(q[i, :6] - base[:6])) > eps or abs(q[i, 6] - base[6]) > eps:
            return i
    return None


def episode_events(task, frames, ticks, q, checkpoints):
    """Timing events of one episode.

    frames: per-frame label rows ({frame_index, physics_step, ...exit inputs}); ticks/q: Epishelf physics_step and
    proprio; checkpoints: [{checkpoint_id, gate_index, command_stage_tick, event_start_physics_step?,
    event_end_physics_step?}] (stage tick = the independent anchor from the expert's executed plan).
    """
    events = []
    for checkpoint in checkpoints:
        e, stable = first_exit(
            task, frames, checkpoint.get("event_start_physics_step", -np.inf), checkpoint.get("event_end_physics_step", np.inf),
            checkpoint["gate_index"],
        )
        d = departure_frame(ticks, q, checkpoint["command_stage_tick"])
        if e is None or d is None:   # the partner never exits (or the ego never departs) in this record: no event, as in the sidecars
            continue
        events.append({
            "checkpoint_id": checkpoint["checkpoint_id"], "gate_index": checkpoint["gate_index"],
            "e_frame": e["frame_index"], "e_physics_step": e["physics_step"],
            "e_stable_frame": (stable or e)["frame_index"],
            "d_proxy_frame": d, "d_proxy_physics_step": int(ticks[d]),
        })
    return events


def write_sidecar(rows, events_by_episode, output):
    """rows: manifest episode rows; events_by_episode: {episode_id: [event, ...]} -> sidecar json (train+val)."""
    episodes = {
        r["episode_id"]: {k: r[k] for k in ("task", "split", "frames", "scene_seed", "kind")}
        | {"events": events_by_episode[r["episode_id"]]}
        for r in rows
    }
    Path(output).write_text(json.dumps({"all_episodes_ready": True, "episodes": episodes}, indent=1) + "\n")
