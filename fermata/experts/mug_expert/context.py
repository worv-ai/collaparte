from __future__ import annotations


import hashlib










import numpy as np


TASK_SPEC = {"object_attr": "mug", "coupled": False, "success_mode": "stock", "height_min": None, "grasp_eps": 0.05,
             "upright_dot_min": None, "lift_height": None}
DEFAULT_CFG = {"force_eps": 0.001, "collision_force": 15.0}
EPS_DEVIATION = 0.03


def task_spec(task: str) -> dict:
    if task != "hanging_mug":
        raise NotImplementedError(task)
    return TASK_SPEC


def mesh_surface_samples(vertices, triangles, h: float) -> np.ndarray:
    """Points on a triangle mesh's surface at spacing ~h: each triangle carries a barycentric lattice
    finer than h/2 (n = ceil(longest edge / (h/2)) subdivisions), and the union is thinned to the one
    point nearest each voxel centre of an h grid (anchored at the origin). Deterministic (no rng):
    every surface point lies within about h of a sample. Vectorised by lattice size."""
    v = np.asarray(vertices, dtype=float).reshape(-1, 3)
    tri = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    if len(tri) == 0 or len(v) == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1802')
    a, b, c = (v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]])
    longest = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1), np.linalg.norm(a - c, axis=1)]), axis=0)
    ns = np.maximum(1, np.ceil(longest / (0.5 * float(h)))).astype(np.int64)
    parts = []
    for n in np.unique(ns):
        sel = ns == n
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing='ij')
        m = i + j <= n
        u, w = (i[m] / float(n), j[m] / float(n))
        parts.append((a[sel][:, None, :] + u[None, :, None] * (b[sel] - a[sel])[:, None, :] + w[None, :, None] * (c[sel] - a[sel])[:, None, :]).reshape(-1, 3))
    return voxel_thin(np.concatenate(parts), h)

def voxel_thin(points, h: float) -> np.ndarray:
    """One point per occupied voxel of an h grid: the point nearest the voxel's centre (ties by
    lexicographic order), returned in voxel order --- deterministic."""
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    if len(p) == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1829')
    key = np.floor(p / float(h)).astype(np.int64)
    d2 = (((key + 0.5) * float(h) - p) ** 2).sum(axis=1)
    order = np.lexsort((p[:, 2], p[:, 1], p[:, 0], d2, key[:, 2], key[:, 1], key[:, 0]))
    ks = key[order]
    first = np.ones(len(ks), dtype=bool)
    first[1:] = np.any(ks[1:] != ks[:-1], axis=1)
    return p[order[first]]

def _box_mesh(half):
    hx, hy, hz = (float(x) for x in half)
    v = np.array([[sx * hx, sy * hy, sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    f = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return (v, np.asarray(f, dtype=np.int64))

def shape_surface_samples(shape, h: float):
    """Link-frame surface samples of one SAPIEN collision shape (its local pose applied), or None for
    a shape type this reader does not know: convex / triangle mesh (vertices x scale), box, sphere,
    capsule, cylinder."""
    name = type(shape).__name__.lower()
    if hasattr(shape, 'get_triangles') and hasattr(shape, 'get_vertices'):
        v = np.asarray(shape.get_vertices(), dtype=float) * np.asarray(getattr(shape, 'get_scale', lambda: 1.0)(), dtype=float)
        pts = mesh_surface_samples(v, shape.get_triangles(), h)
    elif 'box' in name and hasattr(shape, 'half_size'):
        pts = mesh_surface_samples(*_box_mesh(shape.half_size), h)
    else:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1900')
    lp = shape.get_local_pose() if hasattr(shape, 'get_local_pose') else None
    if lp is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1909')
    q = np.asarray(lp.q, dtype=float)
    return pts @ _quat_rot(q).T + np.asarray(lp.p, dtype=float)

def _quat_rot(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = w * w + x * x + y * y + z * z
    s = 0.0 if n < 1e-12 else 2.0 / n
    return np.array([[1 - s * (y * y + z * z), s * (x * y - w * z), s * (x * z + w * y)], [s * (x * y + w * z), 1 - s * (x * x + z * z), s * (y * z - w * x)], [s * (x * z - w * y), s * (y * z + w * x), 1 - s * (x * x + y * y)]])

def arm_surface_samples(handles: dict, h: float) -> tuple[dict, list]:
    """{link name: (m, 3) link-frame surface samples of its collision shapes} for the handles given
    ({name: link}); a link with no readable shape falls back to its origin (a note says so). Returns
    (samples, notes)."""
    out, notes = ({}, [])
    for nm in sorted(handles):
        parts = []
        shapes = list(handles[nm].get_collision_shapes())
        for sh in shapes:
            pts = shape_surface_samples(sh, h)
            if pts is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1942')
            elif len(pts):
                parts.append(pts)
        if parts:
            out[nm] = voxel_thin(np.concatenate(parts), h)
        else:
            out[nm] = np.zeros((1, 3))
            notes.append(f'{nm}: no readable collision shape -> its origin')
    return (out, notes)

def arm_samples_digest(samples: dict | None, h: float | None) -> str | None:
    """A hash of the sample set (names, spacing, points at 1e-9 m): the clean and the reactive
    contexts must agree on it (V0)."""
    if not samples:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:1957')
    dg = hashlib.sha1(f'h={float(h):.9f}'.encode('ascii'))
    for nm in sorted(samples):
        dg.update(nm.encode('utf-8'))
        dg.update(np.round(np.asarray(samples[nm], dtype=float), 9).tobytes())
    return dg.hexdigest()[:16]

def build_context(env, task: str, cfg: dict) -> dict:
    """Cache the naming / geometry facts that ``assemble_obs`` needs every step.

    Link-name sets are derived from the *joints* (arm joints + gripper joints), which works in
    both embodiment layouts: aloha-agilex loads ONE articulation for both arms, so an
    entity-level split would be impossible.
    """
    robot = env.robot
    spec = task_spec(task)

    def _child_names(joints):
        out = []
        for j in joints:
            jt = j[0] if isinstance(j, (tuple, list)) else j
            out.append(jt.child_link.get_name())
        return out
    left_arm_links = _child_names(getattr(robot, 'left_arm_joints', []) or [])
    right_arm_links = _child_names(getattr(robot, 'right_arm_joints', []) or [])

    def _body_closure(joints, other_joints):
        """v3.9.17 (I5): every link that belongs to this arm's body --- the arm joints' child links, the
        parent of its first joint (its base) unless both arms share it, and every link hanging off those
        (castor, wheel). A partner touching its OWN base is a self-contact, not a collision."""
        jts = [j[0] if isinstance(j, (tuple, list)) else j for j in joints]
        ots = [j[0] if isinstance(j, (tuple, list)) else j for j in other_joints]
        names = {jt.child_link.get_name() for jt in jts}
        base, obase = (jts[0].parent_link, ots[0].parent_link if ots else None)
        if base is not None and (obase is None or base.get_name() != obase.get_name()):
            names.add(base.get_name())
        links = list(jts[0].child_link.articulation.get_links())
        changed = True
        while changed:
            changed = False
            for lk in links:
                par = lk.get_parent()
                if par is not None and par.get_name() in names and (lk.get_name() not in names):
                    names.add(lk.get_name())
                    changed = True
        return names
    left_body_links = _body_closure(getattr(robot, 'left_arm_joints', []) or [], getattr(robot, 'right_arm_joints', []) or [])
    right_body_links = _body_closure(getattr(robot, 'right_arm_joints', []) or [], getattr(robot, 'left_arm_joints', []) or [])
    left_finger_links = set(_child_names(getattr(robot, 'left_gripper', []) or []))
    right_finger_links = set(_child_names(getattr(robot, 'right_gripper', []) or []))

    def _child_links(joints):
        out = []
        for j in joints:
            jt = j[0] if isinstance(j, (tuple, list)) else j
            out.append(jt.child_link)
        return out
    left_grip_links = left_finger_links | set(getattr(robot, 'left_fix_gripper_name', []) or [])
    right_grip_links = right_finger_links | set(getattr(robot, 'right_fix_gripper_name', []) or [])
    obj = find_shared_object(env, task)
    obj_names: set[str] = set()
    if obj is not None:
        obj_names.add(obj.get_name())
        inner = getattr(obj, 'actor', None)
        if inner is not None:
            obj_names.add(inner.get_name())
            try:
                for lk in inner.get_links():
                    pass
            except Exception:
                pass
    obj_names -= set(left_arm_links) | set(right_arm_links) | left_grip_links | right_grip_links
    n_contact = 0
    if obj is not None:
        n_contact = sum((1 for _ in obj.iter_contact_points()))
    dt = float(env.scene.get_timestep())
    arm_dof = max(1, len(robot.get_left_arm_jointState()) - 1)
    registry_error = None
    registry = build_object_registry(env, primary=obj)
    left_links = set(left_arm_links) | left_grip_links | left_body_links - right_body_links
    right_links = set(right_arm_links) | right_grip_links | right_body_links - left_body_links
    arm_err, handles_l, handles_r, samples, sample_notes, h_s = (None, [], [], None, [], None)
    by_name = {}
    for jts in (getattr(robot, 'left_arm_joints', []) or [], getattr(robot, 'right_arm_joints', []) or []):
        jt = jts[0][0] if isinstance(jts[0], (tuple, list)) else jts[0]
        by_name.update({lk.get_name(): lk for lk in jt.child_link.articulation.get_links()})
    handles_l = [by_name[n] for n in sorted(left_links)]
    handles_r = [by_name[n] for n in sorted(right_links)]
    h_s = EPS_DEVIATION / 4.0
    samples, sample_notes = arm_surface_samples({lk.get_name(): lk for lk in handles_l + handles_r}, h_s)
    return {'task': task, 'per_object_giver': task == 'put_bottles_dustbin' and getattr(env, 'role_variant', None) == 'mirrored', 'receiver_disposal_region': getattr(env, 'mirror_receiver_disposal_region', None), 'spec': spec, 'obj': obj, 'objects': registry['objects'], 'object_labels': registry['labels'], 'entity_to_obj': registry['entity_to_obj'], 'primary_idx': registry['primary_idx'], 'object_registry_error': registry_error, 'obj_names': obj_names, 'n_contact': int(n_contact), 'left_arm_links': set(left_arm_links), 'right_arm_links': set(right_arm_links), 'left_grip_links': left_grip_links, 'right_grip_links': right_grip_links, 'left_finger_links': left_finger_links, 'right_finger_links': right_finger_links, 'left_finger_comps': _child_links(getattr(robot, 'left_gripper', []) or []), 'right_finger_comps': _child_links(getattr(robot, 'right_gripper', []) or []), 'left_links': left_links, 'right_links': right_links, 'left_link_handles': handles_l, 'right_link_handles': handles_r, 'left_link_names': [lk.get_name() for lk in handles_l], 'right_link_names': [lk.get_name() for lk in handles_r], 'arm_surface_samples': samples, 'arm_sample_spacing': h_s, 'arm_samples_digest': arm_samples_digest(samples, h_s), 'arm_sample_notes': sample_notes, 'arm_bodies_error': arm_err, 'dt': dt, 'arm_dof': int(arm_dof), 'cfg': cfg, 'obj_rest_z': float(obj.get_pose().p[2]) if obj is not None else None, 'table_z': 0.74 + float(getattr(env, 'table_z_bias', 0.0))}

def _pose7(handle) -> np.ndarray | None:
    """[x, y, z, qw, qx, qy, qz] of a task object (Actor / ArticulationActor wrapper or raw entity),
    read-only; None when unreadable."""
    for getter in ('get_pose', 'get_root_pose'):
        fn = getattr(handle, getter, None)
        if callable(fn):
            ps = fn()
            return np.concatenate([np.asarray(ps.p, dtype=float).reshape(3), np.asarray(ps.q, dtype=float).reshape(4)])
    return None

def _entity_ids(handle) -> set[int]:
    """`per_scene_id` of every physics entity a task object owns (an articulation: all its links)."""
    inner = getattr(handle, 'actor', handle)
    ids: set[int] = set()
    links = None
    fn = getattr(inner, 'get_links', None)
    if callable(fn):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2184')
    for ent in [getattr(lk, 'entity', lk) for lk in links] if links else [inner]:
        pid = getattr(ent, 'per_scene_id', None)
        if isinstance(pid, (int, np.integer)):
            ids.add(int(pid))
    return ids

def _is_dynamic(handle) -> bool:
    """A task object that can move under physics: an articulation, or an entity carrying a
    non-kinematic rigid DYNAMIC body (RoboTwin builds fixed scenery static or kinematic)."""
    inner = getattr(handle, 'actor', handle)
    if callable(getattr(inner, 'get_links', None)):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2200')
    comps = None
    for getter in ('get_components', 'components'):
        v = getattr(inner, getter, None)
        comps = v() if callable(v) else v
        if comps is not None:
            break
    for c in comps or ():
        if 'RigidDynamic' in type(c).__name__:
            return not bool(getattr(c, 'kinematic', False))
    return False

def build_object_registry(env, primary=None) -> dict:
    """v3.9.2 (H1): the scene's dynamic task objects, in a deterministic order, keyed by entity.

    Env attributes sorted by name, lists / tuples expanded by index ("bottles[1]"); an attribute
    counts when it has a pose and is dynamic (`_is_dynamic`: an articulation or a non-kinematic
    rigid dynamic body --- static scenery such as a table, a wall, a dustbin, a rack is excluded),
    the robot is excluded, and an entity already registered under an earlier label is not registered
    twice. Every entity `per_scene_id` of an object (all links of an articulation) maps to its index,
    so contacts are attributed by entity identity, never by name (same-named objects stay apart).
    Artefacts store indices and labels only: the clean and reactive passes are different scenes.
    Read-only: attribute reads, `get_pose`, component inspection. Returns {"objects": [{"idx",
    "label", "handle", "ids"}], "labels", "entity_to_obj", "primary_idx"} (primary_idx = the index
    of the TASK_SPECS object `primary`, None when it is not among them)."""
    objects, entity_to_obj = ([], {})
    names = sorted(vars(env))
    for name in names:
        if name == 'robot':
            continue
        v = getattr(env, name, None)
        items = [(f'{name}[{i}]', x) for i, x in enumerate(v)] if isinstance(v, (list, tuple)) else [(name, v)]
        for label, h in items:
            if h is None or _pose7(h) is None or (not _is_dynamic(h)):
                continue
            ids = _entity_ids(h)
            if not ids or any((i in entity_to_obj for i in ids)):
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2244')
            idx = len(objects)
            objects.append({'idx': idx, 'label': label, 'handle': h, 'ids': ids})
            for i in ids:
                entity_to_obj[i] = idx
    primary_idx = None
    if primary is not None:
        pids = _entity_ids(primary)
        primary_idx = next((o['idx'] for o in objects if o['ids'] & pids), None)
    return {'objects': objects, 'labels': [o['label'] for o in objects], 'entity_to_obj': entity_to_obj, 'primary_idx': primary_idx}

def find_shared_object(env, task: str):
    """Registry lookup for the shared object, with a deterministic discovery fallback.

    Split out of ``build_context`` because the CLEAN pass needs the object *before* the context
    exists (the reference-timeline hook samples the object pose while ``play_once`` runs).
    """
    spec = task_spec(task)
    obj = _resolve_object_attr(env, spec['object_attr']) if spec['object_attr'] else None
    if obj is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2312')
    return obj

def _resolve_object_attr(env, attr: str):
    """Resolve an ``object_attr`` registry value to an env attribute.

    Plain attribute name, plus ONE generic extension for tasks whose manipulables live in a
    LIST attribute (v3.9 registration round: put_bottles_dustbin's ``self.bottles``):
    ``"name[i]"`` indexes into the sequence. Any resolution failure returns None --- the
    discovery fallback then applies --- because a conditional spawn that produced a short
    list must degrade deterministically, never crash the episode.
    """
    if attr.endswith(']') and '[' in attr:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2326')
    return getattr(env, attr, None)

def scan_contacts(env, ctx: dict) -> dict:
    """One pass over the physics contacts -> per-arm forces, object touch flags, collisions.

    Force is estimated as |sum of contact-point impulses| / dt. SAPIEN reports impulses per
    substep, so this is the mean normal+friction force over the last physics step — the same
    quantity the L0 rules threshold on.

    v3.9.1: ``{arm}_pinch_obj`` --- an ANTIPODAL PINCH: True iff the arm's gripper has at least two
    finger links (``ctx["{arm}_finger_links"]``) and EVERY one of them touches the object (a contact
    above ``force_eps``, the same reading as ``{arm}_touch_obj``); False otherwise; None when fewer
    than two finger links are known (the pinch is then undefined, never guessed).
    ``{arm}_pinch_force`` --- the pinch's ANTIPODAL force: the number of finger links times the
    SMALLEST finger-link/object force, i.e. the part of the finger force that every finger carries
    (the squeeze); None when the pinch is undefined. For a balanced squeeze with the palm off it
    equals ``{arm}_grip_obj_force`` (the summed reading `grip_force_hi` was calibrated on); what it
    leaves out is exactly the unbalanced part. A one-sided finger or palm push carries its load on
    one side: ``{arm}_pinch_obj`` reads False when the other finger is off the object, and when
    the other finger merely grazes it (touching above ``force_eps``, so the pinch reads True) the
    antipodal force is that graze, however hard the push.

    v3.9.2 (H2): ``{arm}_touch_objs`` --- the registry indices (``ctx["entity_to_obj"]``, by entity
    ``per_scene_id``, never by name) of the objects the arm's gripper links touch above
    ``force_eps``, as a sorted tuple; accumulated in the same loop, after the legacy name-based
    accumulation of each contact, which is unchanged.

    v3.9.3 (record-only): ``contact_pairs`` --- every contact the collision clause below is ABOUT,
    above ``force_eps`` rather than above ``collision_force``: arm<->arm (any links of the two arms)
    and a non-gripper arm link on anything, as ``{"a|b": force}`` (the two body names, arm<->arm
    sorted; the summed force of the pair over this step). The clean pass records it per row
    (``ref_object_record["contact_pairs"]``), the demonstration's own contact envelope that
    ``collision_ref_metrics`` measures the reactive collisions against.

    v3.9.10: ``supported_objs`` --- the registry objects in contact (above ``force_eps``) with any body
    that is not an arm link: the table, a container, another object, scenery. An object in contact
    with nothing at all (no arm, no support) is in free flight; `handoff_metrics` reads this for its
    unsupported-object clause instead of the height proxy alone (a toy lying in a basket on the table
    sits above its own first height with no arm on it, and is supported).
    """
    cfg = ctx['cfg']
    dt = max(ctx['dt'], 1e-09)
    fmin = float(cfg['force_eps'])
    fcol = float(cfg['collision_force'])
    e2o = ctx.get('entity_to_obj') or {}
    touch_objs: dict[str, set] = {'left': set(), 'right': set()}
    r = {'left_total_force': 0.0, 'right_total_force': 0.0, 'left_obj_force': 0.0, 'right_obj_force': 0.0, 'left_env_force': 0.0, 'right_env_force': 0.0, 'left_grip_obj_force': 0.0, 'right_grip_obj_force': 0.0, 'left_touch_obj': False, 'right_touch_obj': False, 'left_pinch_obj': None, 'right_pinch_obj': None, 'left_pinch_force': None, 'right_pinch_force': None, 'collision': False, 'collision_pairs': [], 'contact_pairs': {}}
    fingers = {arm: set(ctx.get(f'{arm}_finger_links') or ()) for arm in ('left', 'right')}
    supported: set = set()
    finger_on_obj: dict[str, set] = {'left': set(), 'right': set()}
    finger_force: dict[str, dict] = {'left': {}, 'right': {}}
    object_finger_force = {arm: {} for arm in ('left', 'right')} if ctx.get('per_object_giver') else None

    def _pinch():
        for arm in ('left', 'right'):
            if len(fingers[arm]) >= 2:
                r[f'{arm}_pinch_obj'] = fingers[arm] <= finger_on_obj[arm]
                f_min = min((float(finger_force[arm].get(k, 0.0)) for k in fingers[arm]))
                r[f'{arm}_pinch_force'] = float(len(fingers[arm])) * f_min
            else:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2428')
            r[f'{arm}_touch_objs'] = tuple(sorted(touch_objs[arm]))
            if object_finger_force is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2436')
        r['supported_objs'] = tuple(sorted(supported))
        return r

    def side_of(name):
        if name in ctx['left_links']:
            return 'left'
        if name in ctx['right_links']:
            return 'right'
        return None
    contacts = env.scene.get_contacts()
    for c in contacts:
        n0 = c.bodies[0].entity.name
        n1 = c.bodies[1].entity.name
        imp = np.zeros(3, dtype=float)
        for p in c.points:
            imp += np.asarray(p.impulse, dtype=float)
        f = float(np.linalg.norm(imp)) / dt
        if f < fmin:
            continue
        o0 = e2o.get(getattr(c.bodies[0].entity, 'per_scene_id', None))
        o1 = e2o.get(getattr(c.bodies[1].entity, 'per_scene_id', None))
        s0, s1 = (side_of(n0), side_of(n1))
        if s0 is None and s1 is None:
            for o_ in (o0, o1):
                if o_ is not None:
                    supported.add(int(o_))
            continue
        if s0 is not None and s1 is not None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2489')
        arm = s0 if s0 is not None else s1
        arm_link = n0 if s0 is not None else n1
        other = n1 if s0 is not None else n0
        is_grip = arm_link in ctx[f'{arm}_grip_links']
        is_obj = other in ctx['obj_names']
        r[f'{arm}_total_force'] += f
        if is_obj:
            r[f'{arm}_obj_force'] += f
            if is_grip:
                r[f'{arm}_grip_obj_force'] += f
                r[f'{arm}_touch_obj'] = True
                if arm_link in fingers[arm]:
                    finger_on_obj[arm].add(arm_link)
                    finger_force[arm][arm_link] = finger_force[arm].get(arm_link, 0.0) + f
        else:
            r[f'{arm}_env_force'] += f
        other_obj = o1 if s0 is not None else o0
        if is_grip and other_obj is not None:
            touch_objs[arm].add(int(other_obj))
            if object_finger_force is not None and arm_link in fingers[arm]:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2521')
        if not is_grip:
            _k = f'{arm_link}|{other}'
            r['contact_pairs'][_k] = r['contact_pairs'].get(_k, 0.0) + f
        if not is_grip and f > fcol:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): runner.py:2530')
    return _pinch()
