"""The arithmetic the device benchmark times is checked with everything else.

RQ3(c) reports what each remedy costs on the handset, and that number is only
meaningful if the benchmark performs the operation the remedy actually is. The
decision is written in C++ so it can run on the device, which would otherwise
put it outside the reach of this suite; compiling and running it here keeps it
inside.

Skipped when no host C++ compiler is available, since the measurement itself
is cross-compiled for arm64 and does not depend on one.
"""
from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile

import pytest

DEVICE = pathlib.Path(__file__).resolve().parents[1] / "device"
COMPILER = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")


@pytest.mark.skipif(COMPILER is None, reason="no host C++ compiler")
def test_decide_matches_its_definitions():
    with tempfile.TemporaryDirectory() as tmp:
        binary = pathlib.Path(tmp) / "test_decide"
        build = subprocess.run(
            [COMPILER, "-std=c++17", "-O2", "-Wall",
             "-o", str(binary), str(DEVICE / "test_decide.cpp")],
            capture_output=True, text=True)
        assert build.returncode == 0, build.stderr
        run = subprocess.run([str(binary)], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        assert "all checks passed" in run.stdout
