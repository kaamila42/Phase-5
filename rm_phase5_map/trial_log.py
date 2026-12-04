"""Run folders: results/<label>/ holds start.csv, halfway.csv, summary.json and the pictures
(start/NNN.jpg, halfway/NNN.jpg; NNN = the picture column of the csv)."""
from __future__ import annotations

import csv
import json
import math
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

START_HEADER = ["picture", "t", "beta1_rad", "beta2_rad", "beta3_rad", "z1_rad", "z2_rad"]
HALF_HEADER = ["picture", "t", "beta1_rad", "beta4_rad", "beta5_rad", "z3_rad", "z4_rad"]
LABEL_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def new_run_dir(results_dir: Path, label: str) -> Path:
    """results/<label>/ for a new run.  A finished run (status OK) is never replaced; a run that
    did not finish (stopped, or no summary) is replaced when its label is used again."""
    if not LABEL_RE.match(label or "") or label == "calibration":
        raise ValueError(f"run label must be letters, digits, _ or - and not 'calibration' (got {label!r})")
    target = Path(results_dir).expanduser() / label
    if target.exists():
        status = read_json(target / "summary.json").get("status")
        if status == "OK":
            raise FileExistsError(f"{target} is a finished run: use another label")
        if not (target / "summary.json").exists() and not (target / "start").is_dir():
            raise FileExistsError(f"{target} exists and is not a run folder: use another label")
        shutil.rmtree(target)
        print(f"replacing {label} (previous attempt did not finish: {status or 'no summary'})")
    for sub in ("", "start", "halfway"):
        (target / sub).mkdir(parents=True, exist_ok=True)
    return target


def run_dir(results_dir: Path, label: str) -> Path:
    path = Path(results_dir).expanduser() / label
    if not (path / "summary.json").is_file():
        raise FileNotFoundError(f"no run {label!r} in {path.parent}")
    return path


def list_runs(results_dir: Path) -> List[Path]:
    """Run folders in label order (t1, t2, ..., t10)."""
    root = Path(results_dir).expanduser()
    runs = [p for p in root.iterdir() if (p / "summary.json").is_file()] if root.is_dir() else []
    key = lambda p: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", p.name)]
    return sorted(runs, key=key)


def write_csv(path: Path, header: Sequence[str], rows: Iterable[Sequence]):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([f"{v:.9f}" if isinstance(v, float) else v for v in row])


def read_csv(path: Path) -> List[Dict[str, float]]:
    with open(path, newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def write_json(path: Path, data: dict):
    def clean(o):
        if isinstance(o, float) and not math.isfinite(o):
            return None
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if hasattr(o, "item"):
            return clean(o.item())
        return o
    Path(path).write_text(json.dumps(clean(data), indent=2) + "\n")


def read_json(path: Path, default: Optional[dict] = None) -> dict:
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else ({} if default is None else default)
