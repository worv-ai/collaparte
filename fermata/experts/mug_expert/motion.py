"""v8 union-skill table regrasp and open-finger load-support references."""
PROTOCOLS = ('right-native-grasp-left-body-hold-for-air-regrasp', 'open-finger-bottom-support-during-right-regrasp')
DETAILS = ({'id': 'P2-O', 'native_skill': 'O', 'status': 'prototype', 'new_expert_candidate': True, 'initial_role': 'left table supplier / right rack hanger', 'notes': 'After original native table supply, right uses its original grasp and lifts the mug upright. Left takes the lower body with union bottle-like whole-body receiving and reuses union receive/grasp/hold/release while right frees its initial transport grip and reseats at the actual own-side rim wall. Right hangs after left withdrawal. New role is receiver and aerial holder. Necessity is unproven: right table-only reseating is a falsifying bypass hypothesis.'}, {'id': 'P2-X', 'native_skill': 'X', 'status': 'prototype', 'new_expert_candidate': True, 'initial_role': 'left table supplier / right rack hanger', 'notes': 'Right lifts central mug by its native table grasp below rack success; left prepares an inclined open-finger bearing and right aligns its bottom/COM onto that plane and carries load while right reseats its overhead grip. New left motor is nonprehensile load support and withdrawal. Union grasp/air-handoff or table-only reseating are falsifying bypasses; necessity and physical feasibility remain hypotheses, not established policy results.'})

def _mug_section(obj, model_id, *, handle=False, bottom=False, opposite_to=None, body_height=None, body_front=None, outside_direction=None):
    """Locate the rim wall, outer handle arc, or base centre on real geometry."""
    import json
    import struct
    from pathlib import Path
    import envs
    import numpy as np
    path = Path(envs.__file__).parent.parent / 'assets/objects/039_mug/collision' / f'base{model_id}.glb'
    data = path.read_bytes()
    size = struct.unpack_from('<I', data, 12)[0]
    gltf = json.loads(data[20:20 + size])
    binary = memoryview(data)[28 + size:]

    def array(index):
        accessor = gltf['accessors'][index]
        view = gltf['bufferViews'][accessor['bufferView']]
        dtype = {5123: '<u2', 5125: '<u4', 5126: '<f4'}[accessor['componentType']]
        width = 3 if accessor['type'] == 'VEC3' else 1
        offset = view.get('byteOffset', 0) + accessor.get('byteOffset', 0)
        return np.frombuffer(binary, dtype=dtype, count=accessor['count'] * width, offset=offset).reshape(-1, width)
    height = float(obj.config['functional_matrix'][1][1][3]) + 0.02 if bottom else float(obj.config['functional_matrix'][0][1][3] if handle else obj.config['contact_points_pose'][0][1][3])
    if body_height is not None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:105')
    intersections = []
    handle_parts = []
    for node in gltf['nodes']:
        if 'mesh' not in node:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:110')
        for primitive in gltf['meshes'][node['mesh']]['primitives']:
            vertices = array(primitive['attributes']['POSITION']).astype(float)
            vertices += np.asarray(node.get('translation', [0, 0, 0]))
            triangles = vertices[array(primitive['indices']).reshape(-1, 3)]
            if handle:
                handle_parts.append(triangles)
            if body_front is not None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:118')
            for a, b in ((0, 1), (1, 2), (2, 0)):
                start, end = (triangles[:, a], triangles[:, b])
                valid = (start[:, 1] - height) * (end[:, 1] - height) <= 0
                valid &= np.abs(end[:, 1] - start[:, 1]) > 1e-08
                start, end = (start[valid], end[valid])
                fraction = (height - start[:, 1]) / (end[:, 1] - start[:, 1])
                intersections.extend(start + fraction[:, None] * (end - start))
    if not intersections:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:137')
    pose = obj.get_pose().to_transformation_matrix()
    points = np.asarray(intersections) * np.asarray(obj.config['scale'])
    points = points @ pose[:3, :3].T + pose[:3, 3]
    up = pose[:3, 1]
    functional = np.asarray(obj.get_functional_point(0, 'matrix'))
    outside = functional[:3, 3] - pose[:3, 3] if handle else np.array([1.0, -0.7, 0.0] if outside_direction is None else outside_direction, dtype=float)
    if opposite_to is not None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:149')
    outside -= np.dot(outside, up) * up
    outside /= np.linalg.norm(outside)
    point = points[np.argmax(points @ outside)] - 0.002 * outside
    if handle:
        section = np.asarray(intersections)
        hole_z = float(obj.config['functional_matrix'][0][2][3])
        outer_z = float(section[:, 2].min() if hole_z < 0 else section[:, 2].max())
        plane = hole_z + 0.125 * (outer_z - hole_z)
        centre_x = float(obj.config['functional_matrix'][0][0][3])
        intervals = []
        for triangles in handle_parts:
            start = triangles[:, 0]
            a, b = (triangles[:, 1] - start, triangles[:, 2] - start)
            determinant = a[:, 0] * b[:, 2] - b[:, 0] * a[:, 2]
            valid = np.abs(determinant) > 1e-10
            start, a, b, determinant = (start[valid], a[valid], b[valid], determinant[valid])
            x, z = (centre_x - start[:, 0], plane - start[:, 2])
            u = (x * b[:, 2] - b[:, 0] * z) / determinant
            v = (a[:, 0] * z - x * a[:, 2]) / determinant
            valid = (u >= -1e-07) & (v >= -1e-07) & (u + v <= 1 + 1e-07)
            ys = start[valid, 1] + u[valid] * a[valid, 1] + v[valid] * b[valid, 1]
            if len(ys):
                intervals.append((float(ys.min()), float(ys.max())))
        occupied = []
        for lo, hi in sorted(intervals):
            if occupied and lo <= occupied[-1][1] + 0.0001:
                occupied[-1][1] = max(hi, occupied[-1][1])
            else:
                occupied.append([lo, hi])
        if len(occupied) < 2:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:190')
        hole_height = (occupied[-1][0] - occupied[-2][1]) * float(obj.config['scale'][1])
        if hole_height < 0.041:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:193')
        local = np.array([centre_x, sum(occupied[-1]) / 2, plane])
        point = pose[:3, :3] @ (local * np.asarray(obj.config['scale'])) + pose[:3, 3]
    if bottom:
        local = np.asarray(intersections)
        centre = (local.min(axis=0) + local.max(axis=0)) / 2
        centre[1] = float(obj.config['functional_matrix'][1][1][3]) if body_height is None else height
        point = pose[:3, :3] @ (centre * np.asarray(obj.config['scale'])) + pose[:3, 3]
    contact = np.eye(4)
    jaw = functional[:3, 2] if handle else outside
    if handle:
        point -= np.dot(point - functional[:3, 3], jaw) * jaw
    contact[:3, 1], contact[:3, 2], contact[:3, 3] = (up, -jaw, point)
    contact[:3, 0] = np.cross(up, -jaw)
    if body_height is not None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:213')
    return contact

def _check_mug_plan(p, action, arm='right'):
    """Probe both legs from actual joints, without moving or assuming arm safety."""
    import json
    import numpy as np
    robot = p.env.robot
    entity = getattr(robot, f'{arm}_entity')
    actual = entity.get_qpos().copy()
    names = [joint.get_name() for joint in entity.get_active_joints()]
    indices = [names.index(joint.get_name()) for joint in getattr(robot, f'{arm}_arm_joints')]
    report = {'arm': arm, 'start_ee': list(p.env.get_arm_pose(arm)), 'start_qpos': actual.tolist(), 'legs': []}
    current = actual.copy()
    moves = [command for command in action[1] if command.target_pose is not None]
    for index, command in enumerate(moves):
        name = ('pre', 'final')[index] if len(moves) == 2 else f'waypoint{index}'
        target = np.asarray(command.target_pose).tolist()
        result = getattr(robot, f'{arm}_plan_path')(target, last_qpos=current)
        report['legs'].append({'name': name, 'target': target, 'status': str(result['status'])})
        if result['status'] != 'Success':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:240')
        current[indices] = np.asarray(result['position'])[-1]
    print('MUG_HANDLE_PLAN ' + json.dumps(report), flush=True)

def _clear_takeover(p, giver='right'):
    import transforms3d as t3d
    forward = t3d.quaternions.quat2mat(p.env.get_arm_pose(giver)[3:])[:, 0]
    p.move(f'{giver}: withdraw released fingers along native grasp approach', p.shift(giver, x=float(-0.04 * forward[0]), y=float(-0.04 * forward[1]), z=float(-0.04 * forward[2])))
    p.home(giver)
    p.release(giver, f'{giver}: fully reopen after body withdrawal')

def _require_pinched_load(p, minimum_height=None, arm='right'):
    from .context import scan_contacts
    p.record.event(f'{arm}: measured mug load before contact gate')
    p.require_contact(arm, p.env.mug)
    if not scan_contacts(p.env, p.record.ctx)[f'{arm}_pinch_obj']:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:268')
    if minimum_height is not None and float(p.env.mug.get_pose().p[2]) < minimum_height:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:270')

def _rim_native_grasp(p, arm, site, degrees=20, right_front=False, pad_insertion=0.0, jaw_flip=False):
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:274')

def _raise_for_left(p, body_receiver=False, presentation_x=0.08, presentation_y=-0.24, giver='right', handle_heading_deg=None):
    """Prepare a reachable collaboration height with native-grip withdrawal room."""
    import json
    import numpy as np
    import transforms3d as t3d
    obj, robot = (p.env.mug, p.env.robot)
    if body_receiver or handle_heading_deg is not None:
        import math
        direction = obj.get_pose().to_transformation_matrix()[:3, 2]
        current = p.env.get_arm_pose(giver)
        height = float(obj.get_pose().p[2])
        if handle_heading_deg is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:386')
        else:
            headings = [handle_heading_deg + d for d in (0, -20, 20, -40, 40)]
        tried, turn = ([], None)
        for heading in headings:
            goal = math.atan2(0.0, -1.0) if heading is None else math.radians(heading) + math.pi
            yaw = goal - math.atan2(float(direction[1]), float(direction[0]))
            yaw = (yaw + math.pi) % (2 * math.pi) - math.pi
            quaternion = t3d.quaternions.qmult(t3d.quaternions.axangle2quat([0, 0, 1], yaw), current[3:])
            candidate = p.shift(giver, quat=quaternion)
            if heading is None:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:399')
            entity = getattr(robot, f'{giver}_entity')
            names = [joint.get_name() for joint in entity.get_active_joints()]
            idx = [names.index(joint.get_name()) for joint in getattr(robot, f'{giver}_arm_joints')]
            q = entity.get_qpos().copy()
            target = [command.target_pose for command in candidate[1] if command.target_pose is not None][-1]
            first = getattr(robot, f'{giver}_plan_path')(list(target), last_qpos=q)
            status = str(first['status'])
            if first['status'] == 'Success':
                q[idx] = np.asarray(first['position'])[-1] if np.asarray(first.get('position', [])).size else q[idx]
                ee, cup = (np.asarray(current[:3]), np.asarray(obj.get_pose().p))
                turned_cup = ee + t3d.axangles.axangle2mat([0, 0, 1], yaw) @ (cup - ee)
                moved = np.asarray(target, dtype=float).copy()
                moved[0] += presentation_x - turned_cup[0]
                moved[1] += presentation_y - turned_cup[1]
                second = getattr(robot, f'{giver}_plan_path')(moved.tolist(), last_qpos=q)
                status += '/' + str(second['status'])
                if second['status'] == 'Success':
                    turn = candidate
            tried.append({'handle_heading_deg': heading, 'yaw_deg': math.degrees(yaw), 'turn/transport': status})
            if turn is not None:
                break
        p.env.mug_presentation_heading = {'requested_deg': handle_heading_deg, 'tried': tried}
        if turn is None:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:424')
        _check_mug_plan(p, turn, arm=giver)
        p.move(f'{giver}: turn held mug body toward left receiving workspace', turn)
        _require_pinched_load(p, height - 0.015, arm=giver)
    position = obj.get_pose().p
    transport = p.shift(giver, x=float(presentation_x - position[0]), y=float(presentation_y - position[1]))
    _check_mug_plan(p, transport, arm=giver)
    p.move(f'{giver}: transport native held mug into shared front workspace', transport)
    _require_pinched_load(p, arm=giver)
    start = np.asarray(p.env.get_arm_pose(giver))
    qpos = getattr(robot, f'{giver}_entity').get_qpos().copy()
    names = [joint.get_name() for joint in getattr(robot, f'{giver}_entity').get_active_joints()]
    indices = [names.index(joint.get_name()) for joint in getattr(robot, f'{giver}_arm_joints')]
    withdrawal = -0.04 * t3d.quaternions.quat2mat(start[3:])[:, 0]
    attempts, selected = ([], None)
    deltas = (0.1, 0.08, 0.06, 0.04, 0.02, 0.0) if body_receiver else (0.14, 0.12, 0.1, 0.08, 0.06, 0.04, 0.02, 0.0)
    for delta in deltas:
        target = start.copy()
        target[2] += delta
        held = getattr(robot, f'{giver}_plan_path')(target.tolist(), last_qpos=qpos)
        report = {'lift': delta, 'target': target.tolist(), 'held': str(held['status'])}
        if held['status'] == 'Success':
            held_qpos = qpos.copy()
            positions = np.asarray(held.get('position', []))
            if positions.size:
                held_qpos[indices] = positions[-1]
            else:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:454')
            clear = target.copy()
            clear[:3] += withdrawal
            result = getattr(robot, f'{giver}_plan_path')(clear.tolist(), last_qpos=held_qpos)
            report['withdraw'] = str(result['status'])
            if result['status'] == 'Success' and np.asarray(result.get('position', [])).size:
                selected = delta
        attempts.append(report)
        if selected is not None:
            break
    print('MUG_LOADED_HEIGHT ' + json.dumps(attempts), flush=True)
    if selected is None:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:472')
    height = float(obj.get_pose().p[2])
    if selected:
        p.move(f'{giver}: raise held mug with measured withdrawal reserve', p.shift(giver, z=selected))
    _require_pinched_load(p, height + selected - 0.015, arm=giver)

def _receive_body(p, *, grip_height=0.025, checked_height=0.055, entry_width=None):
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:480')

def run(p, variant):
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): hanging_mug.py:688')
