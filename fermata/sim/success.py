"""One Scorer composed from the TaskSpec: native goal AND measured-contact contract AND the task's extras.

success = native goal
          AND per-task contact contract   (physical-completion v1/v2; assembly: the configured CompletionMonitor)
          AND lift-level profile          (spec.lift_level; severe-tilt guard over the observed lift interval)
          AND handover cooperation        (when the tape declares ``cooperation_protocol``; spec.cooperation milestones)
and, for the mug, ``terminal_support`` is the same predicate evaluated during the 500-tick passive tail.
Contacts are attributed by physics-entity id; forces are impulse / dt above a noise floor.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

MIN_FINGER_FORCE_N = 0.1
FORCE_EPS = 1e-3
COOPERATION_PROTOCOL = "physical-handover-cooperation-v2"


def entity_ids(handle) -> set[int]:
    """``per_scene_id`` of every physics entity a task object owns (an articulation: all its links)."""
    inner = getattr(handle, "actor", handle)
    links = None
    if callable(getattr(inner, "get_links", None)):
        try:
            links = list(inner.get_links())
        except Exception:  # noqa: BLE001
            links = None
    ids = set()
    for ent in [getattr(lk, "entity", lk) for lk in links] if links else [inner]:
        pid = getattr(ent, "per_scene_id", None)
        if isinstance(pid, (int, np.integer)):
            ids.add(int(pid))
    return ids


def robot_links(robot):
    """Per side: finger links, all links, arm links (names), derived from the arm/gripper joints."""
    def child(joints):
        return [(j[0] if isinstance(j, (tuple, list)) else j).child_link.get_name() for j in joints]

    def closure(joints, other):
        jts = [j[0] if isinstance(j, (tuple, list)) else j for j in joints]
        ots = [j[0] if isinstance(j, (tuple, list)) else j for j in other]
        names = {jt.child_link.get_name() for jt in jts}
        base, obase = jts[0].parent_link, (ots[0].parent_link if ots else None)
        if base is not None and (obase is None or base.get_name() != obase.get_name()):
            names.add(base.get_name())
        links, changed = list(jts[0].child_link.articulation.get_links()), True
        while changed:
            changed = False
            for lk in links:
                par = lk.get_parent()
                if par is not None and par.get_name() in names and lk.get_name() not in names:
                    names.add(lk.get_name())
                    changed = True
        return names

    arms = {s: getattr(robot, f"{s}_arm_joints") or [] for s in ("left", "right")}
    body = {s: closure(arms[s], arms["right" if s == "left" else "left"]) for s in arms}
    out = {}
    for s, other in (("left", "right"), ("right", "left")):
        fingers = set(child(getattr(robot, f"{s}_gripper") or []))
        grip = fingers | set(getattr(robot, f"{s}_fix_gripper_name", []) or [])
        arm = set(child(arms[s]))
        out[s] = {"fingers": fingers, "arm": arm, "all": arm | grip | (body[s] - body[other])}
    return out


def finger_forces(env, actor, side="right"):
    """Force (N) of each finger link of ``side`` on ``actor`` (a task object or assembly part) at the last physics step."""
    ids, fingers, dt = entity_ids(actor), robot_links(env.robot)[side]["fingers"], float(env.scene.get_timestep())
    forces = dict.fromkeys(sorted(fingers), 0.0)
    for contact in env.scene.get_contacts():
        entities = [b.entity for b in contact.bodies]
        mine = [e for e in entities if e.per_scene_id in ids]
        finger = [e for e in entities if e.name in fingers]
        if mine and finger and mine[0] is not finger[0]:
            force = float(np.linalg.norm(sum(np.asarray(p.impulse, dtype=float) for p in contact.points)) / dt)
            if force >= FORCE_EPS:
                forces[finger[0].name] += force
    return forces


class Contacts:
    """Measured contact evidence of the task objects (entity-id attributed)."""

    def __init__(self, env, task_spec, arm_scope="arm"):
        """``arm_scope``: which links attribute a contact to an arm: ``arm`` (arm joints' links, evaluation) or ``all`` (arm, gripper
        and the arm's own body links: how the collected data attribute ``robot_contact_by_arm``)."""
        links = robot_links(env.robot)
        self.fingers = {s: links[s]["fingers"] for s in links}
        self.arm_links = {s: links[s][arm_scope] for s in links}
        self.robot_links = links["left"]["all"] | links["right"]["all"]
        if any(len(v) != 2 for v in self.fingers.values()):
            raise ValueError("physical completion requires two identified fingers per hand")
        self.dt = float(env.scene.get_timestep())
        handles = {n: getattr(env, n) for n in task_spec.objects}
        self.bottles = []
        if task_spec.name == "put_bottles_dustbin":
            self.bottles = [f"bottles[{i}]" for i in range(len(env.bottles))]
            if not self.bottles or len(env.bottles) != env.bottle_num:
                raise ValueError("missing bottle identities for physical completion")
            handles.update(zip(self.bottles, env.bottles, strict=True))
        self.ids = {label: entity_ids(h) for label, h in handles.items()}
        if any(not ids for ids in self.ids.values()):
            raise ValueError("physical completion requires known object and fixture entity ids")
        self.labels = {}
        for label, ids in self.ids.items():
            for eid in ids:
                if eid in self.labels:
                    raise ValueError("task objects/fixtures share a physics entity id")
                self.labels[eid] = label
        self.receiver = str(env.handover_arm_tag) if task_spec.name == "handover_mic" else None
        self.env = env

    def observe(self):
        finger = {l: {s: defaultdict(float) for s in self.fingers} for l in self.ids}
        robot = dict.fromkeys(self.ids, False)
        by_arm = {l: dict.fromkeys(self.arm_links, False) for l in self.ids}
        neighbors = {l: set() for l in self.ids}
        pairs = defaultdict(float)
        for contact in self.env.scene.get_contacts():
            entities = [b.entity for b in contact.bodies]
            labels = [self.labels.get(e.per_scene_id) for e in entities]
            if not any(l is not None for l in labels):
                continue
            impulse = np.zeros(3)
            for p in contact.points:
                impulse += np.asarray(p.impulse, dtype=float)
            if not np.isfinite(impulse).all():
                raise ValueError("nonfinite contact impulse")
            force = float(np.linalg.norm(impulse) / self.dt)
            if force < FORCE_EPS or labels[0] == labels[1]:
                continue
            if all(l is not None for l in labels):
                pairs["|".join(sorted(labels))] += force
            for i, label in enumerate(labels):
                if label is None:
                    continue
                other = entities[1 - i]
                if other.name in self.robot_links:
                    robot[label] = True
                    for s, names in self.arm_links.items():
                        by_arm[label][s] |= other.name in names
                    for s, names in self.fingers.items():
                        if other.name in names:
                            finger[label][s][other.name] += force
                else:
                    neighbors[label].add(labels[1 - i] or f"entity:{other.per_scene_id}")
        return {"objects": {l: {"finger_force_N": {s: {n: float(finger[l][s][n]) for n in sorted(names)}
                                                   for s, names in self.fingers.items()},
                                "robot_contact": robot[l], "robot_contact_by_arm": by_arm[l],
                                "nonrobot_neighbors": sorted(neighbors[l])} for l in self.ids},
                "object_contact_force_N": dict(sorted(pairs.items()))}

    def requirements(self, task, ev):
        objects, pairs = ev["objects"], ev["object_contact_force_N"]
        grasp = lambda l, s: all(objects[l]["finger_force_N"][s][n] >= MIN_FINGER_FORCE_N for n in self.fingers[s])  # noqa: E731
        contact = lambda a, b: pairs.get("|".join(sorted((a, b))), 0) >= FORCE_EPS  # noqa: E731
        released = lambda l: not objects[l]["robot_contact"]  # noqa: E731
        if task in ("lift_pot", "grab_roller"):
            obj = "pot" if task == "lift_pot" else "roller"
            return {"left_object_grasp": grasp(obj, "left"), "right_object_grasp": grasp(obj, "right"),
                    "no_nonrobot_support": not objects[obj]["nonrobot_neighbors"]}
        if task == "handover_mic":
            return {"receiver_microphone_grasp": grasp("microphone", self.receiver)}
        if task == "scan_object":
            return {"distinct_hands": grasp("scanner", "left") and grasp("object", "right")
                    or grasp("scanner", "right") and grasp("object", "left")}
        if task == "hanging_mug":
            return {"mug_rack_contact": contact("mug", "rack"), "mug_released_from_robot": released("mug")}
        if task == "handover_block":
            return {"box_target_contact": contact("box", "target_box"), "box_released_from_robot": released("box")}
        if task == "place_object_basket":
            return {"object_basket_contact": contact("object", "basket"), "object_released_from_robot": released("object"),
                    "basket_grasp": any(grasp("basket", s) for s in self.fingers),
                    "basket_no_external_support": not (set(objects["basket"]["nonrobot_neighbors"]) - {"object"})}
        if task == "stack_blocks_three":
            return {"bottom_block_table_contact": contact("block1", "table"),
                    "middle_bottom_contact": contact("block2", "block1"), "top_middle_contact": contact("block3", "block2"),
                    "blocks_released_from_robot": all(released(f"block{i}") for i in (1, 2, 3))}
        supported = {"dustbin"}  # a bottle may rest on another bottle: require a contact path to the bin
        for _ in self.bottles:
            supported.update(l for l in self.bottles if any(contact(l, s) for s in tuple(supported)))
        return {"bottles_contact_path_to_bin": all(l in supported for l in self.bottles),
                "bottles_released_from_robot": all(released(l) for l in self.bottles)}


@dataclass(frozen=True)
class LiftLevelConfig:
    onset_rise_m: float
    onset_confirm_s: float
    completion_hold_s: float
    tilt_threshold_deg: float
    max_continuous_violation_s: float
    max_total_violation_s: float
    max_sample_gap_s: float


def tilt_degrees(task, q, model_id=None):
    """Pot: angle of local +Z to world +Z. Roller: elevation of its (unoriented) long axis above horizontal."""
    w, x, y, z = (v / math.sqrt(sum(c * c for c in q)) for v in q)
    if task == "lift_pot":
        return math.degrees(math.acos(max(-1., min(1., 1 - 2 * (x * x + y * y)))))
    if model_id not in (0, 2):
        raise ValueError("roller levelness requires model_id 0 or 2")
    vertical = 1 - 2 * (x * x + y * y) if model_id == 0 else 2 * (x * z - w * y)
    return math.degrees(math.asin(min(1., abs(vertical))))


class _Stats:
    def __init__(self, start):
        self.start_s, self.total, self.longest, self.current, self.last_s, self.above, self.violations = start, 0., 0., 0., None, False, 0

    def observe(self, t, angle, threshold):
        if self.last_s is not None and self.above:
            self.total += t - self.last_s
            self.current += t - self.last_s
            self.longest = max(self.longest, self.current)
        self.above = angle > threshold or math.isclose(angle, threshold, rel_tol=0., abs_tol=1e-9)
        if not self.above:
            self.current = 0.
        self.violations += self.above
        self.last_s = t


class LiftLevel:
    """Interval guard: from the first confirmed rise with robot contact/support loss until the goal holds, any sample at or
    above the tilt threshold fails the lift; later recovery never clears it."""

    def __init__(self, task, config, model_id=None, defer_completion=False):
        self.task, self.c, self.model_id, self.defer = task, config, model_id, defer_completion
        self.rest = self.last_t = self.end = self.goal_since = None
        self.pending = self.active = None

    def update(self, t, position, quaternion, *, nonrobot_support, robot_contact, physical_goal):
        if self.end is not None:
            return
        angle = tilt_degrees(self.task, quaternion, self.model_id)
        if self.last_t is not None and not 0 < t - self.last_t <= self.c.max_sample_gap_s + 1e-12:
            raise ValueError("physical sample time is unordered or the coverage gap was exceeded")
        self.last_t = t
        if self.rest is None:
            if nonrobot_support:
                self.rest = float(position[2])
            return
        if self.active is None:
            if not (float(position[2]) - self.rest >= self.c.onset_rise_m and (robot_contact or not nonrobot_support)):
                self.pending = None
                return
            self.pending = self.pending or _Stats(t)
            self.pending.observe(t, angle, self.c.tilt_threshold_deg)
            if t - self.pending.start_s + 1e-12 < self.c.onset_confirm_s:
                return
            self.active, self.pending = self.pending, None
        else:
            self.active.observe(t, angle, self.c.tilt_threshold_deg)
        self.goal_since = (t if self.goal_since is None else self.goal_since) if physical_goal else None
        if not self.defer and self.goal_since is not None and t - self.goal_since + 1e-12 >= self.c.completion_hold_s:
            self.end = t

    def finish(self):
        if self.active is not None and self.goal_since is not None and self.last_t - self.goal_since + 1e-12 >= self.c.completion_hold_s:
            self.end = self.last_t

    @property
    def passes(self):
        """None until the lift interval completed; then whether the configured tolerance held."""
        if self.active is None or self.end is None:
            return None
        s, c = self.active, self.c
        strict = c.max_continuous_violation_s == 0 or c.max_total_violation_s == 0
        return bool((not strict or s.violations == 0) and s.longest <= c.max_continuous_violation_s + 1e-12
                    and s.total <= c.max_total_violation_s + 1e-12)


class Handover:
    """Causal physical cooperation evidence (giver releases only after the receiver holds the same object)."""

    def __init__(self, task_spec, retained_ticks=25, transport_m=0.02):
        self.giver = task_spec.giver
        self.receiver = "right" if self.giver == "left" else "left"
        self.require_airborne = task_spec.airborne_handover
        self.required = task_spec.cooperation
        self.retained_ticks, self.transport_m = retained_ticks, transport_m
        self.prev_tick = self.exclusive_since = self.origin = None
        self.giver_seen = self.excl_seen = self.excl_air_seen = self.bilateral = False
        self.handover_verified = self.receiver_carried = self.receiver_placed = False
        self.prev_receiver_grasp = self.release_pending = False
        self.events = {}

    @staticmethod
    def observation(env, task_spec, physical):
        primary, target = {"handover_block": ("box", "target_box"), "handover_mic": ("microphone", None),
                           "hanging_mug": ("mug", "rack")}[task_spec.name]
        item = physical["objects"][primary]
        obs = {"object_position": list(map(float, getattr(env, primary).get_pose().p)),
               "object_target_contact": target in item["nonrobot_neighbors"] if target else False,
               "object_airborne": not item["nonrobot_neighbors"]}
        for side in ("left", "right"):
            forces = list(item["finger_force_N"][side].values())
            obs[side + "_grasp"] = len(forces) == 2 and all(float(f) >= 0.1 for f in forces)
            obs[side + "_contact"] = item["robot_contact_by_arm"][side]
        return obs

    def observe(self, tick, o):
        if self.prev_tick is not None and tick < self.prev_tick:
            raise ValueError("handover observations must preserve physical time")
        self.prev_tick = tick
        giver, receiver = o.get(self.giver + "_grasp") is True, o.get(self.receiver + "_grasp") is True
        released = o.get(self.giver + "_contact") is False
        pos = o.get("object_position")
        self.giver_seen |= giver
        if giver and not receiver:
            self.excl_seen = True
            self.excl_air_seen |= o.get("object_airborne") is True
        ready = self.excl_air_seen if self.require_airborne else self.excl_seen
        if giver and receiver and ready:
            self.bilateral = True
            self.events.setdefault("receiver_acquired_before_giver_release_tick", tick)
        if self.bilateral and released and receiver:
            if self.exclusive_since is None:
                self.exclusive_since, self.origin = tick, None if pos is None else list(pos)
                self.events.setdefault("giver_release_with_receiver_contact_tick", tick)
            if tick - self.exclusive_since >= self.retained_ticks:
                self.handover_verified = True
                self.events.setdefault("receiver_retained_load_tick", tick)
            if self.origin is not None and pos is not None and math.dist(self.origin, pos) >= self.transport_m:
                self.receiver_carried = True
                self.events.setdefault("receiver_exclusive_transport_tick", tick)
        else:
            self.exclusive_since = self.origin = None
        if giver or o.get(self.giver + "_contact") is True:
            self.release_pending = False
        if self.handover_verified and self.receiver_carried and released and not receiver and self.prev_receiver_grasp:
            self.release_pending = True
        if self.release_pending and released and not receiver and o.get("object_target_contact") is True:
            self.receiver_placed = True
            self.events.setdefault("receiver_target_release_tick", tick)
        self.prev_receiver_grasp = receiver

    def complete(self):
        got = {"handover_verified": self.handover_verified, "receiver_carried": self.receiver_carried,
               "receiver_placed": self.receiver_placed}
        return all(got[k] for k in self.required)

    def evidence(self):
        return {"protocol": COOPERATION_PROTOCOL, "giver": self.giver, "receiver": self.receiver,
                "bilateral_handover_observed": self.bilateral, "handover_verified": self.handover_verified,
                "receiver_carried": self.receiver_carried, "receiver_placed": self.receiver_placed,
                "events": dict(self.events)}


class Scorer:
    """Installed as ``env.check_success`` for the whole episode (evaluated after every physics tick)."""

    def __init__(self, env, task_spec, *, protocol=None, lift_profile=None, cooperation=False, arm_scope="arm"):
        self.env, self.spec = env, task_spec
        self.protocol = protocol or task_spec.success
        self.native_fn = env.check_success          # the env's own goal predicate
        self.native_seen = False
        self.checks = 0
        self.successful = self.last = None
        self.monitor = getattr(env, "completion", None) if task_spec.assembly else None
        if task_spec.assembly and self.monitor is None:
            raise ValueError("assembly scoring requires the env's CompletionMonitor")
        self.contacts = None if task_spec.assembly else Contacts(env, task_spec, arm_scope)
        self.level = None
        self.last_tick = None
        self.last_level_result = False
        if lift_profile is not None:
            entry = lift_profile["tasks"][task_spec.name]
            if entry["base_physical_completion"] != self.protocol:
                raise ValueError("level profile and physical goal versions differ")
            self.level = LiftLevel(task_spec.name, LiftLevelConfig(**entry["limits"]), getattr(env, "model_id", None))
            self.level_obj = {"lift_pot": "pot", "grab_roller": "roller"}[task_spec.name]
        self.handover = Handover(task_spec) if cooperation else None

    # per physics tick (the cooperation tracker needs every tick)
    def on_step(self, tick):
        if self.handover is not None:
            self.handover.observe(tick, Handover.observation(self.env, self.spec, self.contacts.observe()))

    def _physical(self, native):
        tick = getattr(self.env.scene, "steps", None)
        self.checks += 1
        if self.monitor is not None:  # configured native monitor owns released-and-settled completion
            ok = bool(native)
            self.last = {"native": ok, "success": ok, "physics_tick": tick, "criteria_version": self.monitor.criteria_version}
            if ok and self.successful is None:
                self.successful = self.last
            return ok
        if self.protocol == "physical-completion-v2" and self.spec.name == "lift_pot":
            pose = self.env.pot.get_pose()
            q = np.asarray(pose.q, dtype=float)
            geometry = {"height_m": float(pose.p[2]), "upright_dot": float(1 - 2 * (q[1] ** 2 + q[2] ** 2))}
            goals = {"height_above_0_82m": geometry["height_m"] > 0.82, "upright_above_0_8": geometry["upright_dot"] > 0.8}
            if not all(goals.values()):
                return False
            ev = self.contacts.observe()
            checks = {**goals, **self.contacts.requirements("lift_pot", ev)}
            ok = bool(all(checks.values()))
            self.last = {"native": bool(native), "success": ok, "physics_tick": tick, "geometry": geometry,
                         "requirements": checks, **ev}
        else:
            if not native:
                return False
            ev = self.contacts.observe()
            checks = self.contacts.requirements(self.spec.name, ev)
            ok = bool(all(checks.values()))
            self.last = {"native": True, "success": ok, "physics_tick": tick, "requirements": checks, **ev}
        if ok and self.successful is None:
            self.successful = self.last
        return ok

    def __call__(self):
        native = self.native_fn()
        self.native_seen |= bool(native)
        if self.level is None:
            physical = self._physical(native)
        else:
            physical = self._physical(native)
            tick = int(self.env.scene.steps)
            if tick == self.last_tick:
                physical = self.last_level_result  # one level sample per tick
            else:
                self.last_tick = tick
                ev = self.contacts.observe()["objects"][self.level_obj]
                pose = getattr(self.env, self.level_obj).get_pose()
                self.level.update(tick * self.contacts.dt, pose.p, pose.q, nonrobot_support=bool(ev["nonrobot_neighbors"]),
                                  robot_contact=ev["robot_contact"], physical_goal=physical)
                self.last_level_result = physical = physical and self.level.passes
        return physical and (self.handover is None or self.handover.complete())

    def observe(self):
        """Current contact evidence (one instance per independent stateful observer)."""
        return self.contacts.observe()

    def support(self, native, tick=None):
        """The measured goal/release predicate for an explicit ``native`` value (collection teachers' terminal check)."""
        return self._physical(bool(native))

    def terminal_support(self):
        """Mug passive tail: the same measured goal/release/rack-contact predicate (native goal re-read each tick)."""
        return self._physical(bool(self.native_fn()))

    def summary(self):
        out = {"protocol": self.protocol, "task": self.spec.name, "checks": self.checks, "successful": self.successful,
               "last": self.last}
        if self.level is not None:
            out["lift_level"] = {"passes": self.level.passes}
        if self.handover is not None:
            out["cooperation"] = self.handover.evidence()
            out["cooperation_complete"] = self.handover.complete()
        return out
