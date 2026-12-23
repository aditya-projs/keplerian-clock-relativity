"""Rebuild the entire project from scratch: tests -> data -> figures -> PDF manuscript."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = sys.executable


def run_step(label: str, cmd: list[str]) -> None:
    print(f"=== {label} ===")
    subprocess.run(cmd, cwd=ROOT, check=True)


def main() -> None:
    run_step("1. Run pytest unit & validation suite", [PYTHON, "-m", "pytest", "-v", "Code/tests/test_relativity_clock.py"])
    run_step("2a. Run numerical simulation & uncertainty pipeline", [PYTHON, "Code/run_pipeline.py"])
    run_step("2b. Run real CODE MGEX Galileo E14/E18 validation", [PYTHON, "Code/validate_real_mgex.py"])
    run_step("3a. Generate Grade 11 diagram", [PYTHON, "Code/make_grade11_diagram.py"])
    run_step("3b. Generate publication figures", [PYTHON, "Code/make_figures.py"])
    run_step("4. Compile Results/manuscript.pdf", [PYTHON, "Code/build_manuscript_pdf.py"])
    print("=== Full rebuild complete ===")


if __name__ == "__main__":
    main()
