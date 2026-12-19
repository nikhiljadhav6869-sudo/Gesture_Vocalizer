"""Keep a user-local copy of CPython when its Windows package disappears on update."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from uuid import uuid4


def cache():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32:
        raise RuntimeError("Expected 64-bit Windows Python 3.12")
    source = Path(sys.base_prefix)
    root = Path(os.environ["LOCALAPPDATA"]) / "GestureVocalizer" / "Python"
    target = root / (sys.version.split()[0] + "-x64")
    if not target.exists():
        # Publish only a complete, tested runtime. Never copy unrelated packages.
        staging = root / uuid4().hex
        staging.mkdir(parents=True)
        for name in ("python.exe", "pythonw.exe", "LICENSE.txt"):
            shutil.copy2(source / name, staging / name)
        for dll in source.glob("*.dll"):
            shutil.copy2(dll, staging / dll.name)
        for name in ("Lib", "DLLs", "include", "libs", "tcl"):
            shutil.copytree(source / name, staging / name,
                            ignore=shutil.ignore_patterns("site-packages", "__pycache__"))
        verify(staging)
        try:
            staging.rename(target)
        except FileExistsError:
            # Another launcher finished copying the same version first.
            pass
    verify(target)
    print(target)


def verify(folder):
    subprocess.run(
        [str(folder / "python.exe"), "-I", "-B", "-c",
         "import ssl, sqlite3, ctypes, sys, venv; "
         f"sys.exit(0 if sys.version_info[:3] == {sys.version_info[:3]!r} and sys.maxsize > 2**32 else 1)"],
        check=True,
    )


if __name__ == "__main__":
    cache()
