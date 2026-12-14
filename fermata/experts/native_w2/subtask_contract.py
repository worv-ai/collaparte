"""Versioned language/event contract shared by new collection and causal planners."""
from copy import deepcopy
from .labels import TASKS as LEGACY_TASKS
VERSION = 'leftright-p1-subtasks-v2'
LEGACY_VERSION = 'native-expert-and-executed-tape-v1'
SCAN_COMPLETION_VERSION = 'scan-completion-subtasks-v3'
SCAN_COMPLETION_STAGES = {'return_scanner': 'Carry the scanner above its original table position.', 'place_scanner': 'Lower the scanner onto its original table position.', 'release_scanner': 'Open the scanner hand and leave the scanner on the table.', 'withdraw_scanner': 'Withdraw the empty hand above the returned scanner.', 'return_object': 'Carry the scanned object above its original table position.', 'place_object': 'Lower the scanned object onto its original table position.', 'release_object': 'Open the object hand and leave the object on the table.', 'withdraw_object': 'Withdraw the empty hand above the returned object.'}
PHYSICS_HZ = 250
SAMPLE_TICKS = 15
ARMS = ('left', 'right')
TASKS = deepcopy(LEGACY_TASKS)
TASKS['hanging_mug'] = {'goal': 'Receive the mug from the right hand in the air and hang it on the rack.', 'stages': {'wait': 'Keep the left hand clear and wait for the right hand to present the mug.', 'approach_mug': 'Approach the exposed grasp surface of the mug held by the right hand.', 'receive_mug': 'Grasp the exposed surface of the mug while the right hand still supports it.', 'wait_giver_release': 'Maintain the left mug grasp and wait for the right hand to release and withdraw.', 'carry_mug': 'Carry the received mug toward the rack while retaining the grasp.', 'hang_mug': 'Place the mug onto the rack hook.', 'release_mug': 'Release the mug after the rack supports it.', 'withdraw': 'Withdraw the left hand from the hanging mug.', 'grasp_mug': 'Grasp the mug with the right gripper.', 'raise_mug': 'Raise the mug clear of the table with the right gripper.', 'lift_mug': 'Lift the mug clear of the table with the right gripper.', 'present_mug': 'Present the mug in the air with an exposed surface for the left gripper.'}}
TASKS['place_object_basket']['stages'].update(wait='Maintain the left basket grasp and keep the basket still until the right hand releases the object inside it.', wait_object='Maintain the left basket grasp and keep the basket still until the right hand releases the object inside it.', wait_object_placement='Keep the left hand clear until the right hand releases the object inside the basket.', carry_object='Carry the object above the basket while retaining the grasp.', place_object='Lower the object into the basket resting stably on the table.')
TASKS['handover_block']['stages'].update(receive_block='Grasp the exposed end of the block held by the left hand.', carry_block='Carry the received block toward the target.', place_block='Place the received block on the target.', wait_giver_release='Maintain the receiver grasp and wait for the giver to release the block.')
TASKS['put_bottles_dustbin']['stages']['present_bottle'] = 'Present the bottle for the other hand to grasp.'
_ASSEMBLY = {'fabrica_beam': ('Assemble the beam, alternating insertion and base support between hands.', {'0': 'left post cap', '2': 'left post', '3': 'right post', '1': 'right post cap', '6': 'base'}), 'fabrica_plumbers_block': ("Assemble the plumber's block: the left hand inserts the tube and cap, then supports the base while the right hand inserts both pins.", {'0': 'tube', '1': 'first pin', '2': 'base', '3': 'cap', '4': 'second pin'}), 'fabrica_stool': ('Assemble the stool, alternating leg insertion and seat support between hands.', {str(i): 'seat' if i == 2 else f'part {i}' for i in range(9)})}
for (_task, (_goal, _parts)) in _ASSEMBLY.items():
    TASKS[_task] = {'goal': _goal, 'parts': _parts, 'stages': {'wait': 'Maintain the current support grasp and wait for the other hand to complete its assembly step.', 'hold': 'Keep the {arm} arm in its current position.', 'withdraw': 'Withdraw the {arm} hand from the completed assembly.'}}
for _task in TASKS:
    TASKS[_task]['stages']['wait_clearance'] = 'Keep the {arm} arm still until the other arm clears its path.'
TASKS['lift_pot']['stages']['wait_partner_approach'] = 'Keep the left gripper still near its handle and wait for the other hand to approach.'
from .tasks_compat import BENCHMARK_TASKS, SYMMETRIC_TASKS
assert set(BENCHMARK_TASKS) == set(TASKS) - {'scan_object'}
ASYMMETRIC_TASKS = tuple((task for task in BENCHMARK_TASKS if task not in SYMMETRIC_TASKS))
P2_TASKS = ASYMMETRIC_TASKS
P2_EXCLUDED_TASKS = SYMMETRIC_TASKS
ARM_STAGES = {('scan_object', 'right'): {'wait': 'Hold the object steady and wait for the left hand to align the scanner.'}, ('handover_block', 'right'): {'wait': 'Keep the right hand clear and wait for the left hand to present the block.', 'receive_block': 'Grasp the exposed end of the block held by the left hand.', 'wait_giver_release': 'Maintain the right block grasp and wait for the left hand to release it.', 'release_block': 'Release the received block onto the target.'}, ('put_bottles_dustbin', 'right'): {'present_bottle': 'Present the bottle for the left hand to grasp.', 'release_bottle': 'Release the bottle after the left hand securely takes it.', 'wait': 'Hold the bottle steady and wait for the left hand to receive it.'}, ('hanging_mug', 'right'): {'wait': 'Hold the mug steady and wait for the left hand to secure its grasp.', 'approach_mug': 'Move the right gripper toward the mug on the table.', 'release_mug': 'Release the mug after the left hand securely takes its load.', 'withdraw': 'Withdraw the right hand from the mug held by the left hand.'}, ('place_object_basket', 'right'): {'wait': 'Keep the right hand clear while the left hand lifts the loaded basket.'}}
ROLES = {'lift_pot': ('left handle co-lifter', 'right handle co-lifter'), 'grab_roller': ('left end co-lifter', 'right end co-lifter'), 'handover_block': ('giver', 'receiver and target placer'), 'handover_mic': ('giver', 'receiver'), 'hanging_mug': ('airborne receiver and rack hanger', 'airborne giver'), 'place_object_basket': ('basket carrier', 'object placer'), 'put_bottles_dustbin': ('own-bottle disposer and receiver', 'own-bottle supplier'), 'scan_object': ('scanner operator', 'object presenter'), 'stack_blocks_three': ('red and blue block placer', 'green block placer'), 'fabrica_beam': ('initial base support then left post and cap insertion', 'right post and cap insertion then base support'), 'fabrica_plumbers_block': ('tube and cap inserter then base supporter', 'base supporter then two-pin inserter'), 'fabrica_stool': ('first-side inserter then seat supporter', 'initial seat supporter then second-side inserter')}
LEFT_ORDER = {'lift_pot': ('approach', 'grasp', 'wait', 'lift'), 'grab_roller': ('approach_roller', 'grasp_roller', 'wait', 'lift_roller'), 'handover_block': ('approach_block', 'grasp_block', 'raise_block', 'present_block', 'wait', 'release_block', 'withdraw'), 'handover_mic': ('approach_microphone', 'grasp_microphone', 'present_microphone', 'wait', 'release_microphone', 'withdraw'), 'hanging_mug': ('wait', 'receive_mug', 'wait_giver_release', 'carry_mug', 'hang_mug', 'release_mug'), 'place_object_basket': ('wait_object_placement', 'approach_basket', 'grasp_basket', 'lift_basket'), 'put_bottles_dustbin': ('approach_bottle', 'grasp_bottle', 'raise_bottle', 'carry_bottle', 'release_bottle', 'withdraw', 'wait', 'receive_bottle', 'carry_bottle', 'release_bottle', 'withdraw'), 'scan_object': ('approach_scanner', 'grasp_scanner', 'raise_scanner', 'wait', 'align_scanner'), 'stack_blocks_three': ('approach_block', 'grasp_block', 'raise_block', 'place_base', 'release_block', 'withdraw', 'wait', 'approach_block', 'grasp_block', 'raise_block', 'stack_block', 'release_block', 'withdraw'), 'fabrica_beam': ('approach_part6', 'grasp_part6', 'support_part6', 'wait', 'release_support_part6', 'withdraw_part6', 'hold', 'approach_part2', 'grasp_part2', 'lift_part2', 'hold', 'carry_part2', 'insert_part2', 'release_part2', 'withdraw_part2', 'approach_part0', 'grasp_part0', 'lift_part0', 'hold', 'carry_part0', 'insert_part0', 'release_part0', 'withdraw_part0'), 'fabrica_plumbers_block': ('approach_tube0', 'grasp_tube0', 'carry_tube0', 'insert_tube0', 'release_tube0', 'withdraw_tube0', 'approach_cap3', 'grasp_cap3', 'carry_cap3', 'insert_cap3', 'release_cap3', 'withdraw_cap3', 'approach_base2', 'grasp_base2', 'wait', 'release_support_base2'), 'fabrica_stool': tuple((stage + '_part' + part for part in ('1', '5', '0', '8') for stage in ('approach', 'grasp', 'carry', 'insert', 'release', 'withdraw'))) + ('approach_part2', 'grasp_part2', 'wait', 'release_support_part2')}
RIGHT_ORDER = {'lift_pot': ('approach', 'grasp', 'lift'), 'grab_roller': ('approach_roller', 'grasp_roller', 'lift_roller'), 'handover_block': ('wait', 'approach_block', 'receive_block', 'wait_giver_release', 'carry_block', 'place_block', 'release_block'), 'handover_mic': ('wait', 'receive_microphone', 'take_microphone'), 'hanging_mug': ('grasp_mug', 'lift_mug', 'present_mug', 'wait', 'release_mug', 'withdraw'), 'place_object_basket': ('grasp_object', 'carry_object', 'place_object', 'release_object', 'withdraw'), 'put_bottles_dustbin': ('approach_bottle', 'grasp_bottle', 'raise_bottle', 'present_bottle', 'wait', 'release_bottle', 'withdraw'), 'scan_object': ('approach_object', 'grasp_object', 'raise_object', 'present_object'), 'stack_blocks_three': ('approach_block', 'grasp_block', 'raise_block', 'stack_block', 'release_block', 'withdraw'), 'fabrica_beam': tuple(('hold' if stage == 'hold' else stage + '_part' + part for part in ('3', '1') for stage in ('approach', 'grasp', 'lift', 'hold', 'carry', 'insert', 'release', 'withdraw'))) + ('approach_part6', 'grasp_part6', 'support_part6', 'wait', 'release_support_part6', 'withdraw_part6'), 'fabrica_plumbers_block': ('approach_base2', 'grasp_base2', 'wait', 'release_support_base2', 'withdraw_base2') + tuple((stage + '_pin' + part for part in ('1', '4') for stage in ('approach', 'grasp', 'carry', 'insert', 'release', 'withdraw'))), 'fabrica_stool': ('approach_part2', 'grasp_part2', 'wait', 'release_support_part2', 'withdraw_part2') + tuple((stage + '_part' + part for part in ('7', '3', '4', '6') for stage in ('approach', 'grasp', 'carry', 'insert', 'release', 'withdraw')))}
MIRROR_PARTS = {'fabrica_beam': {'2': '3', '3': '2', '0': '1', '1': '0', '6': '6'}, 'fabrica_stool': {'1': '7', '7': '1', '5': '3', '3': '5', '0': '4', '4': '0', '8': '6', '6': '8', '2': '2'}}

def normalize_role_variant(value):
    """Read legacy aliases while writing only the canonical main/mirrored enum."""
    if value in (None, 'baseline', 'main'):
        return 'main'


def task_spec(task, version=VERSION, role_variant='main'):
    role_variant = normalize_role_variant(role_variant)
    if version == SCAN_COMPLETION_VERSION:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:393')
    recipes = TASKS if version == VERSION else LEGACY_TASKS if version == LEGACY_VERSION else None
    if recipes is None or task not in recipes:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:406')
    if role_variant == 'main':
        return recipes[task]

def instruction(task, stage_id, object_id=None, arm='left', version=VERSION, role_variant='main'):
    """One exact instruction for a task/stage/object/arm, shared by every consumer."""
    if arm not in ARMS:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:421')
    role_variant = normalize_role_variant(role_variant)
    if version == SCAN_COMPLETION_VERSION:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:424')
    if role_variant == 'mirrored':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:438')
    spec = task_spec(task, version)
    if stage_id == 'hold':
        text = spec['stages'].get('hold', 'Keep the {arm} arm in its current position.')
    else:
        text = spec['stages'][stage_id]
        if arm == 'right' and task not in ('hanging_mug',):
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:456')
    return text.format(arm=arm, object=object_id or 'object').strip().lower()

def adopt_basket_carrier_labels(rows, role_evidence):
    """Explicit migration of the old POSITIVE-role serial Basket expert only."""
    if role_evidence.get('role_stratum') != 'x_positive' or role_evidence.get('initial_object_positions', {}).get('object', [0])[0] <= 0 or role_evidence.get('role') != 'basket-carrier':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:518')
    allowed = {'wait', 'hold', 'approach_basket', 'grasp_basket', 'lift_basket'}
    if {r['subtask'] for r in rows} - allowed:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:525')
    first_grasp = next((i for (i, r) in enumerate(rows) if r['subtask'] == 'grasp_basket'), None)
    if first_grasp is None or not any((r['subtask'] == 'lift_basket' for r in rows)):
        raise ValueError('Basket source has no grasp/lift carrier sequence')
    adopted = []
    for (i, row) in enumerate(rows):
        item = {**row, 'task': 'place_object_basket', 'arm': 'left', 'role_variant': 'main', 'contract_version': VERSION, 'source_contract_version': LEGACY_VERSION, 'contract_migration': 'legacy-positive-serial-basket-v1'}
        if item['subtask'] == 'wait':
            if item['instruction'].strip().lower() == instruction('place_object_basket', 'wait_clearance'):
                item['subtask'] = 'wait_clearance'
            else:
                item['subtask'] = 'wait_object_placement'
                item['instruction'] = instruction('place_object_basket', 'wait_object_placement')
        validate_label(item)
        adopted.append(item)
    return adopted

def validate_label(row):
    """Reject a changed sentence or task identity before it enters S1 or Oracle."""
    version = row.get('contract_version', LEGACY_VERSION)
    if version == LEGACY_VERSION:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:721')
    if row.get('task_instruction_version') == 'variational-native11-text-v1':
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:723')
    expected = instruction(row['task'], row['subtask'], row.get('object'), row.get('arm', 'left'), version, row.get('role_variant', 'main'))
    if row['instruction'].strip().lower() != expected:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): subtask_contract.py:739')
COOPERATION_PROTOCOL = 'physical-handover-cooperation-v2'

