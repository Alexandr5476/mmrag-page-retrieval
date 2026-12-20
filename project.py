import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STORE = Path(os.environ.get("MMRAG_HOME", ROOT / ".cache")).resolve()
SOURCE = STORE / "teacher"
DATA = SOURCE / "data"
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf8")
