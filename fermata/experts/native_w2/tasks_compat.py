"""Task facts the native collector reads, derived from the single registry ``fermata.tasks``."""
from fermata.tasks import BENCHMARK_TASKS, REGISTRY

SYMMETRIC_TASKS = tuple(n for n in BENCHMARK_TASKS if REGISTRY[n].symmetric)
ASSEMBLY_TASKS = tuple(n for n, s in REGISTRY.items() if s.assembly)
TASK_OBJECTS = {n: s.objects for n, s in REGISTRY.items() if s.objects}
COOPERATION_REQUIREMENTS = {n: s.cooperation for n, s in REGISTRY.items() if s.cooperation}
