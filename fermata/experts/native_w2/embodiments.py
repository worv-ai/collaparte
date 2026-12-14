"""Prepare the pinned YAM station for RoboTwin; keep downloaded assets outside Git."""
import hashlib
from pathlib import Path
YAM_REVISION = '120c3c81400171174604e503943f8d1ebc891058'
MENAGERIE_REVISION = 'cda5236f98383f6fbaa4820c6b18dba892cd087f'
YAM_STATION = 'i2rt/robot_models/station/yam_station_linear_4310_d405'
YAM_APPEARANCE_URL = 'https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.1/Isaac/Robots_Multiphysics/I2RT/yam/urdf/yam.urdf'
YAM_APPEARANCE_SHA256 = '0fc768de1c0ff5789719c3039aa3cfbc3d4ae02ef848fc39c2aebf555223d214'
ROBOT_CHOICES = ('aloha-agilex', 'yam')

def bundle_signature(directory):
    """Fingerprint small robot definitions; meshes are identified by the pinned revision."""
    digest = hashlib.sha256()
    for name in ('source.json', 'config.yml', 'yam.urdf', 'yam.srdf', 'curobo_left.yml', 'curobo_right.yml', 'collision_left.yml', 'collision_right.yml'):
        digest.update(name.encode())
        digest.update((Path(directory) / name).read_bytes())
    return digest.hexdigest()

def check_identity(record, embodiment, signature=None):
    """Old collection records predate robot selection and always used Aloha."""
    previous = record.get('embodiment', 'aloha-agilex')
    if previous != embodiment:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): embodiments.py:44')
    if signature is not None and record.get('embodiment_signature') != signature:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): embodiments.py:46')

def main():
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): embodiments.py:345')
if __name__ == '__main__':
    raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): embodiments.py:352')
