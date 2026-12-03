"""Check that the merged pipeline can run in the current environment."""

import importlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = ["numpy", "pandas", "scipy"]
TYPES = ["torch"]


def status(name):
    try:
        module = importlib.import_module(name)
        return getattr(module, "__version__", "?")
    except Exception as error:
        return "MISSING (%s)" % error


def main():
    print("python      :", sys.version.split()[0], sys.executable)
    for name in REQUIRED:
        print("%-12s: %s" % (name, status(name)))
    print("torch       :", status("torch"), "(only needed by chapter 2)")
    print("model.pt    :", (ROOT / "b04merge" / "type_recognition" / "model.pt").is_file())
    print("profiles    :", (ROOT / "b04merge" / "state_engine" / "profiles.json").is_file())
    for drive in ("D:\\", "C:\\"):
        try:
            usage = shutil.disk_usage(drive)
            print("disk %s free: %.1f GB" % (drive, usage.free / 1e9))
        except OSError:
            pass


if __name__ == "__main__":
    main()
