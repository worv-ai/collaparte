"""Versioned eleven-task language."""
from functools import lru_cache
import json
from pathlib import Path
VERSION = 'variational-native11-text-v1'
PATH = Path(__file__).resolve().parents[3] / 'configs/collect/text_profile.json'
if not PATH.is_file():
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): variational_text_profile.py:10')

@lru_cache(maxsize=1)
def profile():
    value = json.loads(PATH.read_text())
    if value['version'] != VERSION or len(value['tasks']) != 11:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): variational_text_profile.py:17')
    return value

def goal(task, role_variant='main'):
    return profile()['tasks'][task][role_variant]['goal']

def instruction(task, stage, object_id=None, arm='left', role_variant='main'):
    rows = profile()['tasks'][task][role_variant]['subgoals']
    if (task, role_variant, arm, stage, object_id) == ('place_object_basket', 'main', 'left', 'wait', None):
        stage = 'wait_object_placement'
    matches = [r for r in rows if r['arm'] == arm and r['step_id'] == stage and (r['object'] == object_id)]
    if not matches and object_id is not None:
        matches = [r for r in rows if r['arm'] == arm and r['step_id'] == stage and (r['object'] is None)]
    if not matches:
        if task in ('put_bottles_dustbin', 'stack_blocks_three', 'place_object_basket') and stage == 'hold' and (object_id is None):
            from .subtask_contract import instruction as canonical_instruction
            return canonical_instruction(task, stage, object_id, arm, role_variant=role_variant)
    return matches[0]['text'].strip().lower()

def apply_label(row):
    row = dict(row)
    row['source_instruction'] = row['instruction']
    row['instruction'] = instruction(row['task'], row['subtask'], row.get('object'), row.get('arm', 'left'), row.get('role_variant', 'main'))
    row['task_instruction_version'] = VERSION
    return row
