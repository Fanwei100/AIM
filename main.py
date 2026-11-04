"""Unified command-line entry point of the AIM pipeline.

Usage::

    python main.py <stage> [stage arguments ...]
    python main.py <stage> --help          # arguments of one stage

Stages, in pipeline order:

    data              inspect / download a dataset              (MAD/DataLoaders/registry.py)
    phase1            structured baseline agent                 (MAD/SingleRun.py)
    debate            multi-agent debate for a fixed combination
                      or a routing plan                         (MAD/Debate.py)
    aggregate         records -> instance tables                (aim.aggregate)
    train             train an adaptive modality router         (aim.train)
    evaluate          evaluate a router on the benchmarks       (aim.evaluate)
    route             routing plan for online AIM execution     (aim.route)
    shap              SHAP feature importance                   (aim.analysis.shap_analysis)
    best-combination  best-combination distribution             (aim.analysis.best_combination)
    cost              token, latency and training-cost report   (aim.analysis.cost)

Every remaining argument is forwarded unchanged to the stage. The debate engine scripts run
from inside ``MAD/`` (their own imports are relative to that folder); everything else runs
from the repository root.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

#: stage -> (command prefix, working directory)
STAGES = {
    "data": ([sys.executable, "-m", "MAD.DataLoaders.registry"], ROOT),
    "phase1": ([sys.executable, "SingleRun.py"], ROOT / "MAD"),
    "debate": ([sys.executable, "Debate.py"], ROOT / "MAD"),
    "aggregate": ([sys.executable, "-m", "aim.aggregate"], ROOT),
    "train": ([sys.executable, "-m", "aim.train"], ROOT),
    "evaluate": ([sys.executable, "-m", "aim.evaluate"], ROOT),
    "route": ([sys.executable, "-m", "aim.route"], ROOT),
    "shap": ([sys.executable, "-m", "aim.analysis.shap_analysis"], ROOT),
    "best-combination": ([sys.executable, "-m", "aim.analysis.best_combination"], ROOT),
    "cost": ([sys.executable, "-m", "aim.analysis.cost"], ROOT),
}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    stage, rest = argv[0], argv[1:]
    if stage not in STAGES:
        print(f"Unknown stage {stage!r}. Choose one of: {', '.join(STAGES)}", file=sys.stderr)
        return 2
    command, cwd = STAGES[stage]
    return subprocess.run([*command, *rest], cwd=cwd).returncode


if __name__ == "__main__":
    sys.exit(main())
