"""Run every step in order: python run_all.py"""
import subprocess
import sys
from pathlib import Path

scripts = Path(__file__).resolve().parent / "scripts"
for step in sorted(scripts.glob("[0-9]*.py")):
    print(f"\n=== {step.name} ===", flush=True)
    subprocess.run([sys.executable, str(step)], cwd=scripts, check=True)
