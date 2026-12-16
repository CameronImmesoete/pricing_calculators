"""Capacity-constrained yield management and Littlewood's Rule calculator.

Computes Occupancy Rate, Average Realized Rate (ARR), RevPAR, Price Efficiency,
Revenue Opportunity Efficiency, and Littlewood's optimal protection level and
discount booking limit under normally distributed high-fare demand.
Standalone and Pyodide-ready.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist

import numpy as np


def _validate_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _validate_positive(name: str, value: float) -> float:
    val = _validate_finite(name, value)
    if val <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {val}.")
    return val


def _validate_non_negative(name: str, value: float) -> float:
    val = _validate_finite(name, value)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val}.")
    return val


def _expected_min_normal(mean: float, std: float, cap: float) -> float:
    """Compute E[min(D, cap)] for D ~ Normal(mean, std^2)."""
    if cap <= 0.0:
        return 0.0
    std_norm = NormalDist(0.0, 1.0)
    z = (cap - mean) / std
    pdf_z = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    cdf_z = std_norm.cdf(z)
    return max(0.0, mean * cdf_z - std * pdf_z + cap * (1.0 - cdf_z))


@dataclass(frozen=True)
class YieldManagementResult:
    """Yield efficiency diagnostics and Littlewood's optimal seat/room protection."""

    capacity: float
    rack_rate: float
    discount_rate: float
    high_demand_mean: float
    high_demand_std: float
    high_units_sold: float
    low_units_sold: float
    total_units_sold: float
    realized_revenue: float
    occupancy_rate_pct: float
    average_realized_rate: float
    revpar: float
    price_efficiency_pct: float
    revenue_opportunity_efficiency_pct: float
    critical_fractile: float
    critical_z: float
    unconstrained_protection_level: float
    optimal_protection_level: float
    discount_booking_limit: float
    expected_high_sold_at_opt: float
    expected_revenue_at_opt: float


def calculate_yield_management(
    capacity: float,
    rack_rate: float,
    discount_rate: float,
    high_demand_mean: float,
    high_demand_std: float,
    high_units_sold: float = 65.0,
    low_units_sold: float = 115.0,
) -> YieldManagementResult:
    """Calculate capacity yield metrics and Littlewood's Rule protection level."""
    cap = _validate_positive("capacity", capacity)
    p_high = _validate_positive("rack_rate", rack_rate)
    p_low = _validate_positive("discount_rate", discount_rate)
    if p_low >= p_high:
        raise ValueError(
            f"discount_rate ({p_low}) must be strictly less than rack_rate ({p_high})."
        )

    mu = _validate_non_negative("high_demand_mean", high_demand_mean)
    sigma = _validate_positive("high_demand_std", high_demand_std)
    q_high = _validate_non_negative("high_units_sold", high_units_sold)
    q_low = _validate_non_negative("low_units_sold", low_units_sold)

    total_sold = q_high + q_low
    if total_sold > cap + 1e-9:
        raise ValueError(
            f"Total units sold ({total_sold}) cannot exceed total capacity ({cap})."
        )

    realized_revenue = p_high * q_high + p_low * q_low
    occupancy_pct = (total_sold / cap) * 100.0
    arr = realized_revenue / total_sold if total_sold > 0.0 else 0.0
    revpar = realized_revenue / cap
    price_efficiency_pct = (arr / p_high) * 100.0
    roe_pct = (revpar / p_high) * 100.0

    critical_fractile = 1.0 - (p_low / p_high)
    critical_z = NormalDist(0.0, 1.0).inv_cdf(critical_fractile)
    unconstrained_y = mu + sigma * critical_z
    optimal_y = min(max(0.0, unconstrained_y), cap)
    booking_limit = cap - optimal_y

    exp_high_sold = _expected_min_normal(mu, sigma, optimal_y)
    exp_rev_at_opt = p_low * booking_limit + p_high * exp_high_sold

    return YieldManagementResult(
        capacity=cap,
        rack_rate=p_high,
        discount_rate=p_low,
        high_demand_mean=mu,
        high_demand_std=sigma,
        high_units_sold=q_high,
        low_units_sold=q_low,
        total_units_sold=total_sold,
        realized_revenue=realized_revenue,
        occupancy_rate_pct=occupancy_pct,
        average_realized_rate=arr,
        revpar=revpar,
        price_efficiency_pct=price_efficiency_pct,
        revenue_opportunity_efficiency_pct=roe_pct,
        critical_fractile=critical_fractile,
        critical_z=critical_z,
        unconstrained_protection_level=unconstrained_y,
        optimal_protection_level=optimal_y,
        discount_booking_limit=booking_limit,
        expected_high_sold_at_opt=exp_high_sold,
        expected_revenue_at_opt=exp_rev_at_opt,
    )


def plot_yield_management(
    result: YieldManagementResult,
    output_path: str | Path = "Yield_Management_Graph.png",
) -> Path:
    """Plot Littlewood's high-fare demand distribution and expected revenue vs protection level."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    fig = plt.figure(figsize=(13.0, 5.0))

    # Left panel: Normal PDF with shaded tail P(D_H > y*) = p_low / p_high
    ax1 = fig.add_subplot(1, 2, 1)
    x_lo = max(0.0, result.high_demand_mean - 3.5 * result.high_demand_std)
    x_hi = max(result.capacity, result.high_demand_mean + 3.5 * result.high_demand_std)
    x_grid = np.linspace(x_lo, x_hi, 300)
    pdf = (
        np.exp(-0.5 * ((x_grid - result.high_demand_mean) / result.high_demand_std) ** 2)
        / (result.high_demand_std * math.sqrt(2.0 * math.pi))
    )
    ax1.plot(x_grid, pdf, color="#1f77b4", linewidth=2.0, label="High-Fare Demand PDF")
    tail_mask = x_grid >= result.optimal_protection_level
    spill_tail_prob = 1.0 - NormalDist(
        result.high_demand_mean, result.high_demand_std
    ).cdf(result.optimal_protection_level)
    ax1.fill_between(
        x_grid[tail_mask],
        0.0,
        pdf[tail_mask],
        color="#ff9896",
        alpha=0.65,
        label=f"Spill Tail P(D > y*) = {spill_tail_prob:.2f}",
    )
    ax1.axvline(
        result.optimal_protection_level,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Optimal Protection y* = {result.optimal_protection_level:.2f}",
    )
    ax1.set_title("Littlewood's Rule: Critical Tail Probability")
    ax1.set_xlabel("High-Fare Demand Units")
    ax1.set_ylabel("Probability Density")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    # Right panel: Expected revenue vs protection level y in [0, C]
    ax2 = fig.add_subplot(1, 2, 2)
    y_grid = np.linspace(0.0, result.capacity, 200)
    exp_rev = np.array(
        [
            result.discount_rate * (result.capacity - float(y))
            + result.rack_rate
            * _expected_min_normal(result.high_demand_mean, result.high_demand_std, float(y))
            for y in y_grid
        ]
    )
    ax2.plot(y_grid, exp_rev, color="#2ca02c", linewidth=2.2, label="Expected Total Revenue")
    ax2.axvline(result.optimal_protection_level, color="#d62728", linestyle="--", linewidth=1.3)
    ax2.scatter(
        [result.optimal_protection_level],
        [result.expected_revenue_at_opt],
        color="#d62728",
        s=60,
        zorder=5,
        label=(
            f"y* = {result.optimal_protection_level:.1f}, "
            f"Booking Limit = {result.discount_booking_limit:.1f}"
        ),
    )
    ax2.set_title("Expected Revenue vs High-Fare Protection Level")
    ax2.set_xlabel("Protected Units for High-Fare Class (y)")
    ax2.set_ylabel("Expected Total Revenue ($)")
    ax2.legend(loc="lower center", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        "Capacity-Constrained Yield Management & Littlewood's Rule",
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
        description="Compute yield management efficiency metrics and Littlewood's protection level."
    )
    parser.add_argument("--capacity", type=float, default=200.0, help="Total capacity units")
    parser.add_argument("--rack_rate", type=float, default=300.0, help="Full/rack fare ($)")
    parser.add_argument("--discount_rate", type=float, default=180.0, help="Discount fare ($)")
    parser.add_argument(
        "--high_demand_mean", type=float, default=80.0, help="Mean of high-fare normal demand"
    )
    parser.add_argument(
        "--high_demand_std", type=float, default=20.0, help="Std dev of high-fare normal demand"
    )
    parser.add_argument(
        "--high_units_sold", type=float, default=65.0, help="Realized full-fare units sold"
    )
    parser.add_argument(
        "--low_units_sold", type=float, default=115.0, help="Realized discount-fare units sold"
    )
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Yield_Management_Graph.png"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    res = calculate_yield_management(
        capacity=args.capacity,
        rack_rate=args.rack_rate,
        discount_rate=args.discount_rate,
        high_demand_mean=args.high_demand_mean,
        high_demand_std=args.high_demand_std,
        high_units_sold=args.high_units_sold,
        low_units_sold=args.low_units_sold,
    )

    print(f"Occupancy Rate: {res.occupancy_rate_pct:.2f}%")
    print(f"Average Realized Rate (ARR): ${res.average_realized_rate:,.2f}")
    print(f"RevPAR: ${res.revpar:,.2f}")
    print(f"Price Efficiency (ARR / Rack): {res.price_efficiency_pct:.2f}%")
    print(
        "Revenue Opportunity Efficiency (RevPAR / Rack): "
        f"{res.revenue_opportunity_efficiency_pct:.2f}%"
    )
    print(f"Littlewood Critical Fractile: {res.critical_fractile:.4f}")
    print(f"Littlewood Critical Z-Score: {res.critical_z:.4f}")
    print(f"Optimal Protection Level (y*): {res.optimal_protection_level:.2f} units")
    print(f"Discount Booking Limit (C - y*): {res.discount_booking_limit:.2f} units")
    print(f"Expected Revenue at Littlewood Optimum: ${res.expected_revenue_at_opt:,.2f}")

    if not args.no_plot:
        out_path = plot_yield_management(res)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
