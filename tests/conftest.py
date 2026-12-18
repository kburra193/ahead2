import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("backend", "scripts"):
    sys.path.insert(0, str(ROOT / sub))
