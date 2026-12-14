"""Select the pinned PhysX GJK coefficient without changing other physics settings."""
import hashlib
import os
import struct
from functools import lru_cache
from pathlib import Path
STOCK = 2.0 ** (-23)
CORRECTED = 2.0 ** (-46)
LIBRARY = Path(os.environ.get('LEFTRIGHT_SAPIEN_LIBRARY', '/opt/miniconda3/envs/FastWAM/lib/python3.10/site-packages/sapien.libs/libsapien.so'))
OVERLAY = 'runs/contact-audit/simuguard-2610.41857-v1/engine-physx531-gjk246-v1/libsapien.so'
VARIANTS = {STOCK: ('sapien3b1-physx531-stock', '2941d67f23a0955d80f5808d47aa9b65d4a9d974626183c3c6b42d77794a099d'), CORRECTED: ('sapien3b1-physx531-gjk2m46-v1', 'fa9514bdb4762786334136ac4212d979c45cf51e2fa6c5ed832aa58fcd9b8cbd')}
CORRECTED_RECIPES = {'60532c0ca3d32338497371476b1c4ec598c094ce0b123b60081cb7572f1fd1b5'}

def selection(threshold):
    if type(threshold) not in (int, float) or threshold not in VARIANTS:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physics_engine.py:40')
    (protocol, sha256) = VARIANTS[threshold]
    return {'protocol': protocol, 'gjk_triangle_threshold': threshold, 'library_sha256': sha256}

@lru_cache(maxsize=2)
def verify_loaded(threshold):
    """Run in the simulator after SAPIEN loads, before accepting episode actions."""
    expected = selection(threshold)
    if os.environ.get('LEFTRIGHT_ENGINE_PROTOCOL') != expected['protocol']:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physics_engine.py:68')
    if float(os.environ.get('LEFTRIGHT_GJK_TRIANGLE_THRESHOLD', 'nan')) != threshold:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physics_engine.py:70')
    stat = LIBRARY.stat()
    device = (os.major(stat.st_dev), os.minor(stat.st_dev))
    mapped = False
    for line in Path('/proc/self/maps').read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].endswith('/libsapien.so'):
            mapped |= int(parts[4]) == stat.st_ino and tuple((int(x, 16) for x in parts[3].split(':'))) == device
    if not mapped:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physics_engine.py:79')
    data = LIBRARY.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected['library_sha256']:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physics_engine.py:82')
    target = 5732128 if threshold == CORRECTED else 5757184
    if struct.unpack_from('<f', data, target)[0] != threshold:
        raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physics_engine.py:85')
    for offset in (4067079, 4107973, 4454576, 4456313):
        if offset + 8 + struct.unpack_from('<i', data, offset + 4)[0] != target:
            raise NotImplementedError('outside the released corpus seeds (configs/collect/coverage_seeds.json): physics_engine.py:88')
    return {**expected, 'mapped_library_verified': True, 'threshold_and_loads_verified': True}
