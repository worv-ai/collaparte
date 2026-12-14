"""Role strata measured from initial simulator object poses, never seed or filename."""
import math
import os
ROLE_OBJECTS = {'handover_mic': 'microphone', 'scan_object': 'scanner', 'place_object_basket': 'object', 'stack_blocks_three': 'block1', 'put_bottles_dustbin': 'bottles[0]'}
FIXED_ROLES = {'lift_pot': ('pot', 'co-lift'), 'grab_roller': ('roller', 'co-lift'), 'handover_block': ('box', 'giver'), 'hanging_mug': ('mug', 'presenter')}

def initial_roles(task, record, *, role_variant=None):
    """Return JSON-safe role evidence from a pre-motion object registry sample."""
    from .subtask_contract import normalize_role_variant
    role_variant = normalize_role_variant(role_variant or record.get('role_variant') or os.environ.get('W2_ROLE_VARIANT'))
    objects = record.get('ref_object_record') or {}
    (labels, samples) = (objects.get('labels', []), objects.get('object_poses', []))
    if not labels or not len(samples) or len(labels) != len(samples[0]):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:34')
    clock = record.get('ref_row_phys')
    if clock is not None and (not len(clock) or int(clock[0]) != 0):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:37')
    positions = {label: [float(v) for v in pose[:3]] for (label, pose) in zip(labels, samples[0], strict=True)}
    if not all((len(p) == 3 and all((math.isfinite(v) for v in p)) for p in positions.values())):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:40')
    side = {label: 'L' if p[0] < 0 else 'R' if p[0] > 0 else 'boundary' for (label, p) in positions.items()}
    role_object = ROLE_OBJECTS.get(task)
    if role_object:
        x = positions[role_object][0]
        if x == 0:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:46')
        stratum = 'x_negative' if x < 0 else 'x_positive'
        role = {'handover_mic': ('giver', 'receiver'), 'scan_object': ('scanner', 'object-presenter'), 'place_object_basket': ('object-placer', 'basket-carrier'), 'stack_blocks_three': ('first-block-stacker', 'later-block-stacker'), 'put_bottles_dustbin': ('bottle0-disposer', 'bottle0-receiver')}[task][int(x > 0)]
        variable = True
    else:
        (role_object, role) = FIXED_ROLES[task]
        x = positions[role_object][0]
        if task in ('handover_block', 'hanging_mug') and x >= 0 and (role_variant != 'mirrored'):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:60')
        if role_variant == 'mirrored' and task == 'handover_block':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:62')
        (stratum, variable) = ('fixed', False)
    result = {'role_schema': 'robotwin-initial-role-v1', 'role_variant': role_variant, 'role': role, 'role_stratum': stratum, 'role_variable': variable, 'initial_role_object': role_object, 'initial_role_x': x, 'initial_object_positions': positions, 'initial_object_sides': side, 'initial_pose_source': 'ref_object_record.object_poses[0] at physics tick 0', 'training_role_allowed': task not in ROLE_OBJECTS or x < 0}
    if role_variant == 'mirrored':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:82')
    if task in ('stack_blocks_three', 'put_bottles_dustbin'):
        names = [f'block{i}' for i in (1, 2, 3)] if task == 'stack_blocks_three' else [f'bottles[{i}]' for i in range(3)]
        signature = ''.join((side[name] for name in names))
        if 'boundary' in signature:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:101')
        result.update(object_side_signature=signature, bilateral_layout='L' in signature and 'R' in signature, multi_object_layout=True)
        result['training_role_allowed'] = result['training_role_allowed'] and result['bilateral_layout']
        if task == 'put_bottles_dustbin':
            result['object_processing_order'] = sorted(names, key=lambda name: (positions[name][0] < 0 if role_variant == 'mirrored' else positions[name][0] > 0, positions[name][1]))
        else:
            result['object_processing_order'] = names
    return result

def matches_role(evidence, requested='any', *, require_bilateral_layout=False, object_side_signature='any'):
    if requested not in ('any', 'x_negative', 'x_positive'):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): roles.py:123')
    role_matches = requested == 'any' or evidence['role_stratum'] == requested
    layout_matches = object_side_signature == 'any' or evidence.get('object_side_signature') == object_side_signature
    return role_matches and layout_matches and (not require_bilateral_layout or evidence.get('bilateral_layout', True))
