"""Recreate the audited native7 C inputs from each scene's own clean record."""
import numpy as np

from .dependency_data import (
    current_semantic_intervals,
    dependency_intervals,
)
from .pause_anchors import (
    ROLLER_APPROACH_MODE,
    IneligibleScene,
    roller_contact_approach_anchor,
    sample_collection_pause,
)


def native_sampling_inputs(task, record, scene_seed, split, collection_manifest):
    """Return B's actual candidate set and one current checkpoint for C's sampler."""
    record = {**record, "right_joint_path": record.get("right_joint_path", record.get("right_path"))}
    old = sample_collection_pause(
        task, record, scene_seed, split, collection_manifest["pause_seed"],
        pause_seconds=collection_manifest.get("pause_seconds"),
        anchor_mode=(ROLLER_APPROACH_MODE
                     if collection_manifest["pause_protocol"] == "roller-contact-approach-v3" else None),
    )
    grip = np.asarray(record["drive_tape"]["right"]["grip_val"]).reshape(-1)
    semantic = current_semantic_intervals(task, record)
    dependency = dependency_intervals(task, record)
    if task == "grab_roller":
        anchor = int(roller_contact_approach_anchor(record)["anchor_tick"])
        checkpoint = "coupled_partner_contact"
    elif task == "handover_mic":
        start = old["fixed_evaluation_anchor"]["anchor_tick"]
        midpoint = (float(grip[start]) + float(grip[start:].min())) / 2
        anchor = start + int(np.flatnonzero(grip[start:] <= midpoint)[0])
        checkpoint = "give"
    elif task == "handover_block":
        anchor, checkpoint = semantic[0]["start"], "give"
    elif task == "stack_blocks_three":
        anchor = (semantic[0]["start"] + semantic[0]["end"]) // 2
        checkpoint = "precede"
    elif task == "place_object_basket":
        closed = int(np.flatnonzero(grip < .05)[0])
        anchor = closed + int(np.flatnonzero(grip[closed:] > .05)[0]) - 1
        checkpoint = "precede"
    elif task == "put_bottles_dustbin":
        anchor, checkpoint = old["anchor_tick"], "approach"
    elif task == "lift_pot":
        anchor, checkpoint = old["anchor_tick"], "coupled_partner_contact"
    else:
        raise ValueError("This audit calculation covers only the existing native7 tasks")
    witnessed = [event for event in dependency if event["kind"] == checkpoint
                 and event["start"] <= anchor <= event["end"]]
    if len(witnessed) != 1:
        raise IneligibleScene("The current event does not resolve to one witnessed physical checkpoint")
    event = witnessed[0]
    return {"old_intervals": old["eligible_tick_intervals"], "old_pause_anchor":
            old["fixed_evaluation_anchor"]["anchor_tick"], "checkpoint_start": event["start"],
            "checkpoint_exit": event["end"], "evaluation_anchor": int(anchor), "tape_steps": old["tape_steps"]}
