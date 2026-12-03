"""One registry for every per-task fact of the 11-task benchmark.

All tasks share one structure: the LEFT arm is the ego policy, the RIGHT arm replays a recorded 250 Hz partner tape,
and a partner pause or speed change is a perturbation of that tape. Tasks differ only in the facts below.

- family: where the scene and the collection expert come from.
  ``native``  upstream RoboTwin env + its ``play_once`` expert,
  ``mug``     upstream hanging_mug env + frozen layout + the YAM mug expert,
  ``fabrica`` repo-owned assembly env + the live both-arm assembly planner.
- pause: how a collection pause is held. ``tape`` holds only the partner tape (native); ``both_arms`` holds both
  arms physically (mug, fabrica: their experts plan both arms live).
- success: the physical-completion protocol plus task extras (lift level, handover cooperation, intermediate goal).
"""
from __future__ import annotations

from dataclasses import dataclass

FAMILIES = ("native", "mug", "fabrica")
CONDITIONS = ("Demo", "Pause1", "Pause2", "Pause8", "Pause16", "Speed0.5", "Speed1.5")
PAUSE_SECONDS = {"Pause1": 1, "Pause2": 2, "Pause8": 8, "Pause16": 16}
SPEEDS = {"Speed0.5": 0.5, "Speed1.5": 1.5}


@dataclass(frozen=True)
class TaskSpec:
    name: str
    family: str                         # native | mug | fabrica
    objects: tuple[str, ...] = ()       # actors checked by physical completion
    symmetric: bool = False             # both arms play the same role
    success: str = "physical-completion-v1"
    lift_level: bool = False            # the lift-level (tilt) profile applies
    cooperation: tuple[str, ...] = ()   # handover cooperation milestones that must be reached
    airborne_handover: bool = False     # cooperation requires an airborne giver grasp (mug)
    giver: str = "left"                 # arm that gives in the handover tasks (main roles)
    assembly_goal: str | None = None    # intermediate Fabrica goal scored at evaluation
    assembly_variant: str | None = None  # fabrica variant name inside assembly asset/spec tables
    benchmark: bool = True

    @property
    def pause(self):
        return "tape" if self.family == "native" else "both_arms"

    @property
    def assembly(self):
        return self.family == "fabrica"


_SPECS = (
    TaskSpec("lift_pot", "native", ("pot",), symmetric=True, success="physical-completion-v2", lift_level=True),
    TaskSpec("grab_roller", "native", ("roller",), symmetric=True, lift_level=True),
    TaskSpec("handover_block", "native", ("box", "target_box"),
             cooperation=("handover_verified", "receiver_carried", "receiver_placed")),
    TaskSpec("handover_mic", "native", ("microphone",), cooperation=("handover_verified",)),
    TaskSpec("put_bottles_dustbin", "native", ("dustbin",)),
    TaskSpec("stack_blocks_three", "native", ("block1", "block2", "block3", "table")),
    TaskSpec("scan_object", "native", ("scanner", "object"), benchmark=False),
    TaskSpec("place_object_basket", "native", ("object", "basket")),
    TaskSpec("hanging_mug", "mug", ("mug", "rack"), cooperation=("handover_verified", "receiver_carried", "receiver_placed"),
             airborne_handover=True, giver="right"),
    TaskSpec("fabrica_beam", "fabrica", assembly_goal="beam-column-cap-v1"),
    TaskSpec("fabrica_plumbers_block", "fabrica", assembly_goal="plumber-first-tube-v1", assembly_variant="plumbers_block"),
    TaskSpec("fabrica_stool", "fabrica", assembly_goal="stool-first-leg-v1", assembly_variant="stool_circular"),
)
REGISTRY: dict[str, TaskSpec] = {s.name: s for s in _SPECS}
BENCHMARK_TASKS = tuple(n for n, s in REGISTRY.items() if s.benchmark)


def spec(name: str) -> TaskSpec:
    try:
        return REGISTRY[name]
    except KeyError:
        raise ValueError(f"Unknown task {name!r}; known: {sorted(REGISTRY)}") from None


def tasks_of(family: str) -> tuple[str, ...]:
    return tuple(n for n in BENCHMARK_TASKS if REGISTRY[n].family == family)
