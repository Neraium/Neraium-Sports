import subprocess
import sys

steps = [
    "scripts/pull_nba_teams.py",
    "scripts/run_nba_drift.py",
    "scripts/plot_nba_drift.py",
]

for step in steps:
    print(f"\n[RUNNING] {step}")
    result = subprocess.run([sys.executable, step])

    if result.returncode != 0:
        print(f"\n[FAILED] {step}")
        sys.exit(result.returncode)

print("\n[DONE] Updated NBA stats, drift scores, and charts.")
