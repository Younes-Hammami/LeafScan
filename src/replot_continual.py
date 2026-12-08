"""
replot_continual.py — Redessine les figures de l'étape 2 (olive -> pomme) à partir des JSON, sans réentraîner.

  .venv\\Scripts\\python src\\replot_continual.py

Lit results/results_continual.json et results/continual/run_*.json (qui contiennent l'historique epoch par
epoch), puis réécrit results/continual/continual_curves.png et continual_tradeoff.png.
"""

import json
import sys

from paths import CONTINUAL_RESULTS_DIR, RESULTS_DIR
from train_continual import plot_curves, plot_tradeoff, set_run_order


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    summary = json.loads((RESULTS_DIR / "results_continual.json").read_text(encoding="utf-8"))
    runs = [json.loads((CONTINUAL_RESULTS_DIR / f"run_{r['name']}.json").read_text(encoding="utf-8"))
            for r in summary["runs"]]
    set_run_order(runs)
    ref = summary["olive_reference"]
    plot_curves(runs, ref["val"]["accuracy"], summary["config"]["retention_tol"],
                CONTINUAL_RESULTS_DIR / "continual_curves.png")
    plot_tradeoff(runs, ref["test"]["accuracy"], CONTINUAL_RESULTS_DIR / "continual_tradeoff.png")
    print(f"Figures redessinées dans {CONTINUAL_RESULTS_DIR} ({len(runs)} expériences)")


if __name__ == "__main__":
    main()
