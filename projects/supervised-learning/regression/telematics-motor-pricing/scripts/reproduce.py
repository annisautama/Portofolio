"""Reproduce every result of the study in one command (about 20 minutes).

Usage (from the project root):  python scripts/reproduce.py
Steps: download and verify the data, fit and validate the tariff, the real-claims benchmark
(freMTPL2), the two methods from the literature, the regional benchmarks, and the roadmap chart.
Results go to reports/metrics/ and reports/figures/; the notebooks read them.
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import benchmark, diagnostics, leakage, regional, train  # noqa: E402

STEPS = [
    (
        "download and verify data",
        lambda: runpy.run_path(str(ROOT / "scripts" / "download_data.py"), run_name="__main__"),
    ),
    ("tariff: cross-validation, champion, challenger, implementation", train.run),
    ("benchmark on real claims (freMTPL2)", benchmark.run),
    ("score decomposition, discrimination-free pricing", diagnostics.run),
    ("regional benchmarks: motorcycles, Singapore", regional.run),
    ("overfitting and leakage checks", leakage.run),
    (
        "roadmap chart and pilot credibility",
        lambda: runpy.run_path(str(ROOT / "scripts" / "make_roadmap.py"), run_name="__main__"),
    ),
    (
        "overview figure",
        lambda: runpy.run_path(str(ROOT / "scripts" / "make_overview.py"), run_name="__main__"),
    ),
    (
        "driver-app prototype",
        lambda: runpy.run_path(str(ROOT / "scripts" / "make_driver_app.py"), run_name="__main__"),
    ),
]

if __name__ == "__main__":
    for i, (name, step) in enumerate(STEPS, 1):
        print(f"\n[{i}/{len(STEPS)}] {name}", flush=True)
        step()
    print("\nDone. Open the notebooks (jupyter notebook) or the app (streamlit run app/app.py).")
