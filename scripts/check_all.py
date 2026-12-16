"""Unified local verification runner executing all six repository gates in order.

Gates:
1. ruff check .
2. mypy .
3. pytest --cov=. --cov-fail-under=90
4. CLI smoke check across all 10 root calculators with --no_plot (+ zero stray root PNGs)
5. scripts/check_repo_policy.py
6. scripts/check_public_leaks.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CALCULATORS: tuple[str, ...] = (
    "optimal_price_demand_calculator.py",
    "portfolio_cross_price_calculator.py",
    "promotion_breakeven_calculator.py",
    "van_westendorp_psm_calculator.py",
    "bundling_strategy_calculator.py",
    "two_part_tariff_calculator.py",
    "yield_management_capacity_calculator.py",
    "freemium_tier_economics_calculator.py",
    "skimming_vs_penetration_npv_calculator.py",
    "competitive_bidding_hhi_calculator.py",
)


def _run_step(name: str, cmd: list[str], cwd: Path) -> bool:
    print(f"\n=== [{name}] ===")
    print("Command:", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=cwd, check=False)
    if proc.returncode != 0:
        print(f"FAILED: {name} (exit code {proc.returncode})")
        return False
    print(f"PASSED: {name}")
    return True


def _run_cli_smoke(root: Path) -> bool:
    print("\n=== [Gate 4/6: CLI Smoke Check (10 Calculators --no_plot)] ===")
    for script in CALCULATORS:
        cmd = [sys.executable, str(root / script), "--no_plot"]
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            print(f"FAILED: {script} exited {proc.returncode}")
            if proc.stderr:
                print(proc.stderr)
            return False
        if not proc.stdout.strip():
            print(f"FAILED: {script} produced empty stdout")
            return False
        print(f"  OK: {script} ({len(proc.stdout.strip().splitlines())} output lines)")

    stray_pngs = sorted(p.name for p in root.glob("*.png"))
    if stray_pngs:
        print(f"FAILED: stray PNG file(s) found in repository root: {stray_pngs}")
        return False

    print("PASSED: Gate 4/6: CLI Smoke Check (0 stray PNGs in root)")
    return True


def main() -> int:
    """Execute all six gates in order and exit non-zero on any failure."""
    root = Path(__file__).resolve().parent.parent
    py = sys.executable

    gates: list[tuple[str, list[str]]] = [
        ("Gate 1/6: ruff check .", [py, "-m", "ruff", "check", "."]),
        ("Gate 2/6: mypy .", [py, "-m", "mypy", "."]),
        (
            "Gate 3/6: pytest --cov=. --cov-fail-under=90",
            [py, "-m", "pytest", "--cov=.", "--cov-fail-under=90"],
        ),
    ]

    for name, cmd in gates:
        if not _run_step(name, cmd, root):
            return 1

    if not _run_cli_smoke(root):
        return 1

    post_gates: list[tuple[str, list[str]]] = [
        ("Gate 5/6: check_repo_policy.py", [py, str(root / "scripts" / "check_repo_policy.py")]),
        ("Gate 6/6: check_public_leaks.py", [py, str(root / "scripts" / "check_public_leaks.py")]),
    ]
    for name, cmd in post_gates:
        if not _run_step(name, cmd, root):
            return 1

    print("\nALL 6 GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
