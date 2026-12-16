"""Skimming vs. Penetration multi-period NPV comparison calculator.

Evaluates multi-year price and volume schedules for Strategy A (Price Skimming)
and Strategy B (Market Penetration) with optional annual learning-curve unit
cost reductions, fixed launch investment, and WACC discounting.
Standalone and Pyodide-ready.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_SKIM_PRICES: tuple[float, ...] = (120.0, 105.0, 90.0, 78.0, 68.0)
DEFAULT_SKIM_VOLUMES: tuple[float, ...] = (4000.0, 5500.0, 7500.0, 9500.0, 11000.0)
DEFAULT_PEN_PRICES: tuple[float, ...] = (65.0, 65.0, 62.0, 60.0, 58.0)
DEFAULT_PEN_VOLUMES: tuple[float, ...] = (12000.0, 18000.0, 22000.0, 25000.0, 27000.0)


def _validate_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _validate_non_negative(name: str, value: float) -> float:
    val = _validate_finite(name, value)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val}.")
    return val


def _validate_non_negative_series(name: str, values: Sequence[float]) -> tuple[float, ...]:
    if not values:
        raise ValueError(f"{name} must contain at least 1 period.")
    cleaned: list[float] = []
    for idx, val in enumerate(values):
        cleaned.append(_validate_non_negative(f"{name}[{idx}]", val))
    return tuple(cleaned)


def _parse_float_csv(raw: str) -> list[float]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("Comma-separated numeric schedule cannot be empty.")
    return [float(part) for part in parts]


@dataclass(frozen=True)
class PeriodCashFlow:
    """Single-period financial metrics for a pricing strategy."""

    period: int
    price: float
    volume: float
    unit_vc: float
    revenue: float
    variable_cost: float
    contribution: float
    discounted_cash_flow: float
    cumulative_npv: float


@dataclass(frozen=True)
class StrategyNPVSchedule:
    """Complete multi-period NPV schedule for one pricing strategy."""

    name: str
    periods: tuple[PeriodCashFlow, ...]
    total_revenue: float
    total_contribution: float
    total_pv_contributions: float
    fixed_launch_investment: float
    npv: float


@dataclass(frozen=True)
class SkimmingVsPenetrationResult:
    """Side-by-side NPV comparison of Skimming vs Penetration strategies."""

    skimming: StrategyNPVSchedule
    penetration: StrategyNPVSchedule
    initial_vc: float
    annual_cost_reduction_pct: float
    fixed_launch_investment: float
    wacc_pct: float
    npv_delta_skim_minus_pen: float
    recommended_strategy: str


def _evaluate_schedule(
    name: str,
    prices: Sequence[float],
    volumes: Sequence[float],
    initial_vc: float,
    cost_reduction_rate: float,
    fixed_launch_investment: float,
    wacc_rate: float,
) -> StrategyNPVSchedule:
    rows: list[PeriodCashFlow] = []
    cum_npv = -fixed_launch_investment
    total_rev = 0.0
    total_contrib = 0.0
    total_pv = 0.0

    for idx, (price, volume) in enumerate(zip(prices, volumes, strict=True), start=1):
        unit_vc = initial_vc * ((1.0 - cost_reduction_rate) ** (idx - 1))
        revenue = price * volume
        var_cost = unit_vc * volume
        contribution = revenue - var_cost
        pv = contribution / ((1.0 + wacc_rate) ** idx)
        cum_npv += pv

        total_rev += revenue
        total_contrib += contribution
        total_pv += pv
        rows.append(
            PeriodCashFlow(
                period=idx,
                price=price,
                volume=volume,
                unit_vc=unit_vc,
                revenue=revenue,
                variable_cost=var_cost,
                contribution=contribution,
                discounted_cash_flow=pv,
                cumulative_npv=cum_npv,
            )
        )

    return StrategyNPVSchedule(
        name=name,
        periods=tuple(rows),
        total_revenue=total_rev,
        total_contribution=total_contrib,
        total_pv_contributions=total_pv,
        fixed_launch_investment=fixed_launch_investment,
        npv=cum_npv,
    )


def calculate_skimming_vs_penetration(
    skim_prices: Sequence[float],
    skim_volumes: Sequence[float],
    pen_prices: Sequence[float],
    pen_volumes: Sequence[float],
    initial_vc: float,
    fixed_launch_investment: float,
    wacc_pct: float,
    annual_cost_reduction_pct: float = 0.0,
) -> SkimmingVsPenetrationResult:
    """Compare multi-period discounted cash flows and cumulative NPV across two strategies."""
    sp = _validate_non_negative_series("skim_prices", skim_prices)
    sv = _validate_non_negative_series("skim_volumes", skim_volumes)
    pp = _validate_non_negative_series("pen_prices", pen_prices)
    pv = _validate_non_negative_series("pen_volumes", pen_volumes)

    n = len(sp)
    if not (len(sv) == len(pp) == len(pv) == n):
        raise ValueError("All price and volume schedules must have the exact same period count.")

    vc0 = _validate_non_negative("initial_vc", initial_vc)
    fixed_inv = _validate_non_negative("fixed_launch_investment", fixed_launch_investment)
    wacc = _validate_non_negative("wacc_pct", wacc_pct)
    cost_red = _validate_non_negative("annual_cost_reduction_pct", annual_cost_reduction_pct)
    if cost_red >= 100.0:
        raise ValueError(
            f"annual_cost_reduction_pct must be strictly less than 100%, got {cost_red}."
        )

    skim = _evaluate_schedule(
        "Skimming", sp, sv, vc0, cost_red / 100.0, fixed_inv, wacc / 100.0
    )
    pen = _evaluate_schedule(
        "Penetration", pp, pv, vc0, cost_red / 100.0, fixed_inv, wacc / 100.0
    )

    delta = skim.npv - pen.npv
    if math.isclose(delta, 0.0, abs_tol=1e-6):
        recommended = "Tie"
    elif delta > 0.0:
        recommended = "Skimming"
    else:
        recommended = "Penetration"

    return SkimmingVsPenetrationResult(
        skimming=skim,
        penetration=pen,
        initial_vc=vc0,
        annual_cost_reduction_pct=cost_red,
        fixed_launch_investment=fixed_inv,
        wacc_pct=wacc,
        npv_delta_skim_minus_pen=delta,
        recommended_strategy=recommended,
    )


def plot_skimming_vs_penetration(
    result: SkimmingVsPenetrationResult,
    output_path: str | Path = "Skimming_vs_Penetration_NPV_Graph.png",
) -> Path:
    """Plot discounted annual cash flows and cumulative NPV trajectories."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    fig = plt.figure(figsize=(13.0, 5.0))

    n = len(result.skimming.periods)
    years = np.arange(1, n + 1)
    skim_pv = [p.discounted_cash_flow for p in result.skimming.periods]
    pen_pv = [p.discounted_cash_flow for p in result.penetration.periods]

    ax1 = fig.add_subplot(1, 2, 1)
    width = 0.36
    ax1.bar(years - width / 2, skim_pv, width, color="#1f77b4", label="Skimming PV Cash Flow")
    ax1.bar(years + width / 2, pen_pv, width, color="#2ca02c", label="Penetration PV Cash Flow")
    ax1.axhline(0.0, color="#666666", linewidth=0.8)
    ax1.set_xticks(years)
    ax1.set_xticklabels([f"Year {y}" for y in years])
    ax1.set_ylabel("Present Value Cash Flow ($)")
    ax1.set_title(f"Discounted Period Contributions (WACC = {result.wacc_pct:.1f}%)")
    ax1.legend(loc="best", fontsize=8.5)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2)
    t_axis = np.arange(0, n + 1)
    skim_cum = [-result.fixed_launch_investment] + [
        p.cumulative_npv for p in result.skimming.periods
    ]
    pen_cum = [-result.fixed_launch_investment] + [
        p.cumulative_npv for p in result.penetration.periods
    ]
    ax2.plot(
        t_axis,
        skim_cum,
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label=f"Skimming Cumulative NPV (${result.skimming.npv:,.0f})",
    )
    ax2.plot(
        t_axis,
        pen_cum,
        marker="s",
        linewidth=2.2,
        color="#2ca02c",
        label=f"Penetration Cumulative NPV (${result.penetration.npv:,.0f})",
    )
    ax2.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.1, label="NPV Breakeven ($0)")
    ax2.set_xticks(t_axis)
    ax2.set_xticklabels([f"Yr {t}" for t in t_axis])
    ax2.set_ylabel("Cumulative NPV ($)")
    ax2.set_title(f"Cumulative NPV Trajectory (Winner: {result.recommended_strategy})")
    ax2.legend(loc="best", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        "Skimming vs. Penetration Multi-Period NPV Comparison",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Compare Skimming vs Penetration pricing strategies by multi-period NPV."
    )
    parser.add_argument(
        "--skim_prices",
        type=str,
        default=",".join(str(x) for x in DEFAULT_SKIM_PRICES),
        help="Comma-separated Skimming prices per period ($)",
    )
    parser.add_argument(
        "--skim_volumes",
        type=str,
        default=",".join(str(x) for x in DEFAULT_SKIM_VOLUMES),
        help="Comma-separated Skimming unit volumes per period",
    )
    parser.add_argument(
        "--pen_prices",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PEN_PRICES),
        help="Comma-separated Penetration prices per period ($)",
    )
    parser.add_argument(
        "--pen_volumes",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PEN_VOLUMES),
        help="Comma-separated Penetration unit volumes per period",
    )
    parser.add_argument(
        "--initial_vc", type=float, default=40.0, help="Period 1 unit variable cost ($)"
    )
    parser.add_argument(
        "--annual_cost_reduction_pct",
        type=float,
        default=6.0,
        help="Annual learning-curve unit cost reduction (%%)",
    )
    parser.add_argument(
        "--fixed_launch_investment",
        type=float,
        default=500000.0,
        help="Upfront t=0 fixed launch investment ($)",
    )
    parser.add_argument(
        "--wacc_pct", type=float, default=10.0, help="Annual WACC discount rate (%%)"
    )
    parser.add_argument(
        "--no_plot",
        action="store_true",
        help="Skip generating Skimming_vs_Penetration_NPV_Graph.png",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    res = calculate_skimming_vs_penetration(
        skim_prices=_parse_float_csv(args.skim_prices),
        skim_volumes=_parse_float_csv(args.skim_volumes),
        pen_prices=_parse_float_csv(args.pen_prices),
        pen_volumes=_parse_float_csv(args.pen_volumes),
        initial_vc=args.initial_vc,
        fixed_launch_investment=args.fixed_launch_investment,
        wacc_pct=args.wacc_pct,
        annual_cost_reduction_pct=args.annual_cost_reduction_pct,
    )

    print(f"Skimming Total Revenue: ${res.skimming.total_revenue:,.2f}")
    print(f"Skimming Total Contribution: ${res.skimming.total_contribution:,.2f}")
    print(f"Skimming PV of Contributions: ${res.skimming.total_pv_contributions:,.2f}")
    print(f"Skimming Cumulative NPV: ${res.skimming.npv:,.2f}")
    print(f"Penetration Total Revenue: ${res.penetration.total_revenue:,.2f}")
    print(f"Penetration Total Contribution: ${res.penetration.total_contribution:,.2f}")
    print(f"Penetration PV of Contributions: ${res.penetration.total_pv_contributions:,.2f}")
    print(f"Penetration Cumulative NPV: ${res.penetration.npv:,.2f}")
    print(f"NPV Delta (Skimming - Penetration): ${res.npv_delta_skim_minus_pen:+,.2f}")
    print(f"Recommended Strategy: {res.recommended_strategy}")

    if not args.no_plot:
        out_path = plot_skimming_vs_penetration(res)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
