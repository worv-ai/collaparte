"""Task-specific subgoals from native expert actions and the executed W2 tape."""
import itertools
from bisect import bisect_left
from collections import deque
from functools import wraps
from inspect import signature
TASKS = {'lift_pot': {'goal': 'Lift the pot together with the other arm.', 'stages': {'approach': 'Move the left gripper toward its pot handle.', 'grasp': 'Secure the pot handle with the left gripper.', 'wait': 'Maintain the left grasp and wait until both hands are ready to lift.', 'lift': 'Lift the pot together with the other hand and keep it stable.'}}, 'grab_roller': {'goal': 'Lift the roller together with the other arm.', 'stages': {'approach_roller': 'Move the left gripper toward the left end of the roller.', 'grasp_roller': 'Grasp the left end of the roller.', 'wait': 'Keep the roller supported and wait for the other hand to grasp its end.', 'lift_roller': 'Lift the roller together with the other hand.'}}, 'handover_block': {'goal': 'Hand over the block and place it on the target.', 'stages': {'approach_block': 'Move the left gripper toward the block.', 'grasp_block': 'Grasp the block with the left gripper.', 'raise_block': 'Raise the block clear of the table.', 'present_block': 'Present the free end of the block to the other hand.', 'wait': 'Hold the block steady and wait for the other hand to grasp it.', 'release_block': 'Release the block to the other hand.', 'withdraw': 'Withdraw the left hand from the transferred block.'}}, 'handover_mic': {'goal': 'Pass the microphone from one hand to the other.', 'stages': {'approach_microphone': 'Move the left gripper toward the microphone.', 'grasp_microphone': 'Grasp the microphone with the left gripper.', 'present_microphone': 'Present the microphone for the other hand to grasp.', 'receive_microphone': 'Grasp the exposed part of the microphone held by the other hand.', 'take_microphone': 'Bring the received microphone toward the left side.', 'wait': 'Keep the left hand steady and wait for the other hand to complete its handover step.', 'release_microphone': 'Release the microphone to the other hand.', 'withdraw': 'Withdraw the left hand from the transferred microphone.'}}, 'put_bottles_dustbin': {'goal': 'Put all bottles in the dustbin, handing over bottles when needed.', 'stages': {'approach_bottle': 'Move the left gripper toward the next bottle.', 'grasp_bottle': 'Grasp the bottle with the left gripper.', 'receive_bottle': 'Grasp the exposed part of the bottle held by the other hand.', 'raise_bottle': 'Raise the bottle clear of the table.', 'carry_bottle': 'Move the bottle above the dustbin.', 'release_bottle': 'Release the bottle into the dustbin.', 'wait': 'Keep the left hand steady and wait for the other hand to complete the bottle handover.', 'withdraw': 'Withdraw the left hand to make room for the next bottle.'}}, 'stack_blocks_three': {'goal': 'Stack the red, green and blue blocks in that order.', 'stages': {'approach_block': 'Move the left gripper toward the {object}.', 'grasp_block': 'Grasp the {object} with the left gripper.', 'raise_block': 'Raise the {object} clear of the table.', 'place_base': 'Place the red block at the base of the stack.', 'stack_block': 'Place the {object} on top of the existing stack.', 'release_block': 'Release the {object} onto its support.', 'wait': 'Keep the left hand steady and wait for the other hand to finish placing the supporting block.', 'withdraw': 'Withdraw the left hand from the stack.'}}, 'scan_object': {'goal': 'Present the object and align the scanner with it.', 'stages': {'approach_scanner': 'Move the left gripper toward the scanner.', 'grasp_scanner': 'Grasp the scanner with the left gripper.', 'raise_scanner': 'Raise the scanner clear of the table.', 'approach_object': 'Move the left gripper toward the object to be scanned.', 'grasp_object': 'Grasp the object to be scanned.', 'raise_object': 'Raise the object clear of the table.', 'present_object': 'Present the object to the scanner held by the other hand.', 'align_scanner': 'Align the scanner with the object presented by the other hand.', 'wait': 'Hold the scanner steady and wait for the other hand to present the object.'}}, 'place_object_basket': {'goal': 'Put the object in the basket and lift the basket.', 'stages': {'approach_object': 'Move the left gripper toward the object.', 'grasp_object': 'Grasp the object with the left gripper.', 'raise_object': 'Raise the object clear of the table.', 'insert_object': 'Lower the object into the basket.', 'release_object': 'Release the object inside the basket.', 'withdraw': 'Withdraw the left hand from the basket opening.', 'approach_basket': 'Move the left gripper toward the basket handle.', 'grasp_basket': 'Grasp the basket with the left gripper.', 'lift_basket': 'Lift the basket containing the object.', 'wait': 'Keep the left hand clear and wait for the other hand to finish placing the object in the basket.'}}, 'hanging_mug': {'goal': 'Place the mug for the other hand to pick up and hang on the rack.', 'stages': {'approach_mug': 'Move the left gripper toward the mug.', 'grasp_mug': 'Grasp the mug with the left gripper.', 'raise_mug': 'Raise the mug clear of the table.', 'place_mug': 'Place the mug at the central pickup location for the other hand.', 'release_mug': 'Release the mug onto the table.', 'withdraw': 'Withdraw the left hand so the other hand can pick up the mug.', 'wait': 'Keep the left hand still until the other arm clears its path.'}}}

def task_spec(task):
    if task not in TASKS:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:128')
    return TASKS[task]

def instruction(task, stage, obj='object'):
    if stage == 'hold':
        return 'Keep the left arm in its current position.'
    return task_spec(task)['stages'][stage].format(object=obj)

def primitive_stage(task, helper, operation, obj, *, receiving=False, holding=False, is_open=True):
    """Recipes for the pinned native experts, with explicit role-dependent labels."""
    task_spec(task)
    noun = {'grab_roller': 'roller', 'handover_block': 'block', 'handover_mic': 'microphone', 'put_bottles_dustbin': 'bottle', 'stack_blocks_three': 'block', 'hanging_mug': 'mug'}.get(task, obj)
    if task == 'grab_roller' and helper == 'move_by_displacement':
        return 'lift_roller'
    if helper == 'back_to_origin' or (helper == 'move_by_displacement' and (not holding)):
        return 'withdraw'
    if helper == 'grasp_actor':
        if operation == 'approach':
            return f'approach_{noun}'
        if receiving and task in ('handover_mic', 'put_bottles_dustbin'):
            return f'receive_{noun}'
        return f'grasp_{noun}'
    if operation == 'release':
        return f'release_{noun}'
    if helper == 'place_actor':
        if task == 'stack_blocks_three':
            return 'place_base' if obj == 'red block' else 'stack_block'
        if task == 'scan_object':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:168')
        if task == 'place_object_basket':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:170')
        if task == 'hanging_mug':
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:172')
        if task in ('handover_block', 'handover_mic') and (not is_open):
            return f'present_{noun}'
    if task == 'grab_roller':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:176')
    if task == 'handover_mic':
        return 'take_microphone' if receiving else 'present_microphone'
    if task == 'place_object_basket':
        return 'lift_basket' if obj == 'basket' else 'insert_object' if helper == 'move_to_pose' else 'raise_object'
    if task == 'put_bottles_dustbin' and helper == 'raw':
        return 'carry_bottle'
    if helper == 'move_by_displacement':
        return f'raise_{noun}'

class NativeLabels:
    """Observe native move executions without splitting or changing their commands."""

    def __init__(self, env, task):
        (self.env, self.task) = (env, task)
        self.mirrored = getattr(env, 'role_variant', None) == 'mirrored' and task in ('handover_block', 'put_bottles_dustbin')
        (self.spans, self.pending) = ([], deque())
        (self.objects, self.receiving) = ({}, {})
        task_spec(task)
        for helper in ('grasp_actor', 'place_actor', 'move_by_displacement', 'move_to_pose', 'open_gripper', 'close_gripper', 'back_to_origin'):
            original = getattr(env, helper)
            sig = signature(original)

            def wrap(*args, _fn=original, _sig=sig, _helper=helper, **kwargs):
                bound = _sig.bind(*args, **kwargs)
                bound.apply_defaults()
                result = _fn(*args, **kwargs)
                (side, actions) = result
                side = str(side)
                if side not in ('left', 'right'):
                    return result
                values = bound.arguments
                actor = values.get('actor')
                obj = self.object_name(actor) if actor is not None else self.objects.get(side, 'object')
                other = 'right' if side == 'left' else 'left'
                held = float(getattr(env.robot, f'{side}_gripper_val')) < 0.8
                if _helper == 'grasp_actor':
                    self.receiving[side] = self.objects.get(other) == obj and float(getattr(env.robot, f'{other}_gripper_val')) < 0.8
                    self.objects[side] = obj
                for (index, action) in enumerate(actions):
                    if action.action == 'gripper':
                        operation = 'release' if action.target_gripper_pos >= 0.8 else 'grasp'
                    else:
                        operation = 'approach' if _helper == 'grasp_actor' and index < len(actions) - 2 else 'move'
                    role = {'scan_object': 'scanner' if obj == 'scanner' else 'presenter', 'place_object_basket': 'lifter' if obj == 'basket' else 'placer', 'handover_block': 'giver' if side == 'left' else 'receiver', 'handover_mic': 'receiver' if self.receiving.get(side, False) else 'giver', 'put_bottles_dustbin': 'receiver' if self.receiving.get(side, False) else 'picker'}.get(task, 'co-lifter' if task == 'grab_roller' else 'manipulator')
                    label = {'object': obj, 'helper': _helper, 'operation': operation, 'role': role}
                    if side == 'left':
                        stage = self.mirrored_stage(_helper, operation, index, held) if self.mirrored else primitive_stage(task, _helper, operation, obj, receiving=self.receiving.get(side, False), holding=held, is_open=values.get('is_open', True))
                        label.update(self.command(stage, obj))
                        if self.mirrored:
                            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:261')
                    action.collection_label = label
                return result
            self.replace(helper, wrap)
        original_move = env.move

        def move(first, second=None, *args, **kwargs):
            sides = {str(side): list(actions) for (side, actions) in (x for x in (first, second) if x is not None)}
            (left, right) = (sides.get('left', []), sides.get('right', []))
            self.pending = deque(((left[i] if i < len(left) else None, right[i] if i < len(right) else None) for i in range(max(len(left), len(right)))))
            try:
                return original_move(first, second, *args, **kwargs)
            finally:
                self.pending.clear()
        self.replace('move', move)
        for name in ('take_dense_action', 'together_move_to_pose'):
            original = getattr(env, name)

            def execute(*args, _fn=original, **kwargs):
                if not self.pending:
                    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:286')
                (left, right) = self.pending.popleft()
                start = env.subtask_clock['n']
                label = self.left_label(left)
                result = _fn(*args, **kwargs)
                end = env.subtask_clock['n']
                if end > start:
                    self.spans.append({**label, 'start': start, 'end': end, 'primitive_id': len(self.spans), 'right_action': getattr(right, 'collection_label', None)})
                return result
            self.replace(name, execute)

    def replace(self, name, fn):
        setattr(self.env, name, wraps(getattr(self.env, name))(fn))

    def command(self, stage, obj=None):
        if self.mirrored:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:311')
        return {'subtask': stage, 'instruction': instruction(self.task, stage, obj)}

    def mirrored_stage(self, helper, operation, index, held):
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:323')

    def object_name(self, actor):
        for (attr, label) in (('pot', 'pot'), ('roller', 'roller'), ('box', 'block'), ('microphone', 'microphone'), ('scanner', 'scanner'), ('object', 'object'), ('basket', 'basket'), ('mug', 'mug'), ('block1', 'red block'), ('block2', 'green block'), ('block3', 'blue block')):
            if getattr(self.env, attr, None) is actor:
                return label
        for (index, bottle) in enumerate(getattr(self.env, 'bottles', [])):
            if bottle is actor:
                return f'bottle-{index}'

    def left_label(self, action):
        if action is None:
            if self.mirrored:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:366')
            return {'subtask': 'hold', 'instruction': instruction(self.task, 'hold'), 'object': None}
        if hasattr(action, 'collection_label'):
            return action.collection_label
        obj = self.objects.get('left', 'object')
        stage = self.mirrored_stage('raw', 'move', 0, True) if self.mirrored else primitive_stage(self.task, 'raw', 'move', obj, holding=True)
        return {**self.command(stage, obj), 'object': obj}

def label_replay(task, spans, source_steps, signals, traces):
    """Align every captured observation to its next executed subgoal, not elapsed clean time."""
    mirrored = any((s.get('role_variant') == 'mirrored' for s in spans))
    if mirrored:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:391')
    ends = [s['end'] for s in spans]
    (tick_ends, total) = ([], 0)
    for count in traces['tick_phys']:
        total += count
        tick_ends.append(total)
    if len(source_steps) != total + 1:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:401')
    if total == 0:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:403')
    labels = []
    for step in range(1, total + 1):
        tick = bisect_left(tick_ends, step)
        source = source_steps[step]
        held = traces['stream_kind'][tick] == 'hold'
        waiting = held and (traces['segment'][tick] == 'gate' or traces['clear_hold'][tick])
        if waiting:
            label = {'subtask': 'wait', 'instruction': instruction(task, 'wait'), 'primitive_id': 'wait'}
            if traces['clear_hold'][tick]:
                label['instruction'] = 'Keep the left arm still until the other arm clears its path.'
            if mirrored:
                raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): labels.py:415')
        else:
            label = dict(spans[bisect_left(ends, source)])
        labels.append(label)
    (segment, previous) = (-1, None)
    for label in labels:
        key = (label['subtask'], label['instruction'], label.get('object'))
        if key != previous:
            segment += 1
        (label['segment_id'], previous) = (segment, key)
    rows = []
    for (index, signal) in enumerate(signals):
        tick = signal['physics_step']
        label = dict(labels[min(tick, total - 1)])
        if task == 'grab_roller' and label['subtask'] == 'wait' and (not signal.get('left_grasp', False)):
            label.update(subtask='grasp_roller', instruction=instruction(task, 'grasp_roller'))
        following = signals[index + 1]['physics_step'] if index + 1 < len(signals) else tick
        same = following > tick and all((x['segment_id'] == label['segment_id'] for x in labels[tick:following]))
        valid = label['subtask'] != 'unlabelled'
        if task == 'grab_roller' and label['subtask'] == 'lift_roller':
            valid = valid and signal.get('left_grasp', False) and signal.get('right_grasp', False)
        rows.append({**signal, **{k: label[k] for k in ('subtask', 'instruction', 'segment_id')}, 'task': task, 'goal': task_spec(task)['goal'], 'source_primitive': label['primitive_id'], 'role': label.get('role'), 'object': label.get('object'), 'physical_label_valid': valid, 'label_source': 'native-expert-and-executed-tape-v1', 'seconds': tick / 250, 'next_action_dt_seconds': (following - tick) / 250 if same else None, 'next_action_valid': bool(valid and same), 'visibility_review': 'pending'})
    for (row, following) in itertools.pairwise(rows):
        row['next_action_valid'] = bool(row['next_action_valid'] and following['physical_label_valid'] and (segment_key(row) == segment_key(following)))
    return rows

def segment_key(row):
    return (row.get('segment_id'), row['subtask'], row.get('instruction'))

def stage_segments(rows, minimum_frames=3):
    """Disjoint segments; preserve repeated object operations and break at invalid gaps."""
    groups = []
    for (index, row) in enumerate(rows):
        if not row['physical_label_valid'] or row['physics_step'] % 15:
            continue
        if groups and index == groups[-1][-1] + 1 and (segment_key(row) == segment_key(rows[index - 1])) and (row['physics_step'] - rows[index - 1]['physics_step'] == 15) and rows[index - 1].get('next_action_valid', True):
            groups[-1].append(index)
        else:
            groups.append([index])
    return [g for g in groups if len(g) >= minimum_frames]
