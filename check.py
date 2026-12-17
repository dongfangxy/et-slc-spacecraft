"""Check archived data and optionally compare a freshly reproduced run."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def check_hashes():
    checks = (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    for line in checks:
        expected, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT) and path.is_file(), name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
    print(f"Verified {len(checks)} files.")


def check_panel(root):
    with (root / "delivery/paired.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    records = {(r["method"], int(r["mission"])): r for r in rows}
    methods = {"Hold", "Join", "Safe", "PI", "PIjoin", "Learn"}
    assert len(rows) == 384
    assert set(records) == {(m, i) for m in methods for i in range(64)}
    for field in ("tail_rms", "Ja", "angle_rms", "tv"):
        def values(method):
            return np.array([float(records[method, i][field]) for i in range(64)])
        x, y = values("Learn"), values("Hold")
        if field in ("tail_rms", "Ja"):
            assert (x < y).all(), field
        if field == "tail_rms":
            assert (values("PI") < x).all() and (values("PIjoin") < x).all()
        print(f"{field}: ET-SLC vs ET-ZOH mean change {100*(x.mean()/y.mean()-1):+.4f}%")
    for i in range(64):
        assert float(records["Learn", i]["request_peak"]) <= 1 + 1e-11
    assert max(float(r["motor_error"]) for r in rows) < 1e-10
    result = subprocess.run([sys.executable, "-B", str(ROOT / "src/tables.py"),
                             str(root), "--tables-only"], check=True, capture_output=True,
                            text=True)
    assert json.loads(result.stdout)["checked_cells"] == 110
    print("Checked 110 printed values and 64 paired trials across six methods.")


def compare(a, b, where):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), where
        for k in a:
            compare(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            compare(x, y, f"{where}/{i}")
    else:
        if a == b:
            return
        try:
            ok = math.isclose(float(a), float(b), abs_tol=1e-9, rel_tol=1e-8)
        except (ValueError, TypeError):
            ok = False
        assert ok, (where, a, b)


def compare_run(root):
    count = 0
    for path in sorted(DATA.rglob("*")):
        if not path.is_file() or path.parent == DATA or path.name == "versions.json":
            continue
        rel = path.relative_to(DATA)
        other = root / rel
        if path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as a, np.load(other, allow_pickle=False) as b:
                np.testing.assert_allclose(a["trace"], b["trace"], rtol=1e-8, atol=1e-9,
                                           err_msg=str(rel))
        elif path.suffix == ".csv":
            with path.open(encoding="utf-8") as a, other.open(encoding="utf-8") as b:
                compare(list(csv.reader(a)), list(csv.reader(b)), str(rel))
        elif path.suffix == ".json":
            compare(json.loads(path.read_bytes()), json.loads(other.read_bytes()), str(rel))
        else:
            continue
        count += 1
    print(f"Matched {count} regenerated numerical files.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with Python assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, help="Fresh output of reproduce.py")
    args = parser.parse_args()
    check_hashes()
    check_panel(args.run or DATA)
    if args.run:
        if args.run.resolve() == DATA:
            parser.error("Select a separate freshly reproduced run.")
        compare_run(args.run)
