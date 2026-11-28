"""Stdlib test runner (pytest was not installable in the build sandbox).

Usage:  python -m tests.run_tests        (from the repo root)
`python -m pytest -q` collects exactly the same test_* functions.
"""
import importlib
import pathlib
import sys
import time
import traceback

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))


def main() -> int:
    n_pass = n_fail = 0
    t0 = time.time()
    for path in sorted(HERE.glob("test_*.py")):
        mod = importlib.import_module(f"tests.{path.stem}")
        for name in sorted(dir(mod)):
            if not name.startswith("test_"):
                continue
            fn = getattr(mod, name)
            if not callable(fn):
                continue
            try:
                fn()
                n_pass += 1
                print(f"PASS {path.stem}::{name}")
            except Exception:  # noqa: BLE001
                n_fail += 1
                print(f"FAIL {path.stem}::{name}")
                traceback.print_exc()
    print(f"\n{n_pass} passed, {n_fail} failed in {time.time() - t0:.1f}s")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
