"""Turn collected episodes into Epishelf episodes (train environment): python scripts/pack.py RUN_DIR

``scripts/collect.py`` (simulator environment) leaves ``frames.npz`` + labels per episode; this writes ``episode/`` for each one that is
still unpacked and refreshes ``manifest.json`` / ``timing_sidecar.json`` (the inputs of ``scripts/train.py``)."""
import sys
from pathlib import Path

from fermata.data import epishelf

from fermata import collect

run = Path(sys.argv[1])
for d in sorted(run.glob("*/frames.npz")):
    print(epishelf.pack(d.parent))
collect.write_manifest(run)
