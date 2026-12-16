"""Two-part tariff and block tariff surplus-capture optimizer.

Compares uniform monopoly pricing against optimal two-part tariffs (fixed
access fee F plus per-unit usage fee p) for both homogeneous demand and
two-segment heterogeneous demand (light vs heavy buyers), reporting consumer
surplus capture percentages. Standalone and Pyodide-ready.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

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


def _linear_cs(a: float, b: float, price: float) -> float:
    q = a - b * price
    if q <= 0.0:
        return 0.0
    return 0.5 * (q * q) / b


def _linear_q(a: float, b: float, price: float) -> float:
    return max(0.0, a - b * price)


@dataclass(frozen=True)
class HomogeneousTwoPartResult:
    """Uniform monopoly vs optimal two-part tariff under homogeneous linear demand."""

    demand_intercept: float
    demand_slope: float
    max_wtp: float
    unit_vc: float
    buyer_count: float
    uniform_price: float
    uniform_qty_per_buyer: float
    uniform_total_profit: float
    uniform_cs_per_buyer: float
    uniform_dwl_per_buyer: float
    uniform_surplus_capture_pct: float
    two_part_usage_fee: float
    two_part_fixed_fee: float
    two_part_qty_per_buyer: float
    two_part_total_profit: float
    two_part_surplus_capture_pct: float
    total_efficient_surplus: float


@dataclass(frozen=True)
class TwoSegmentTwoPartResult:
    """Uniform monopoly vs optimal single two-part tariff for light and heavy buyers."""

    light_count: float
    light_a: float
    light_b: float
    heavy_count: float
    heavy_a: float
    heavy_b: float
    unit_vc: float
    uniform_price: float
    uniform_total_profit: float
    uniform_surplus_capture_pct: float
    optimal_strategy: str
    optimal_usage_fee: float
    optimal_fixed_fee: float
    optimal_total_profit: float
    serve_both_usage_fee: float
    serve_both_fixed_fee: float
    serve_both_profit: float
    single_segment_fixed_fee: float
    single_segment_profit: float
    total_efficient_surplus: float
    two_part_surplus_capture_pct: float


def calculate_homogeneous_two_part_tariff(
    demand_intercept: float,
    demand_slope: float,
    unit_vc: float,
    buyer_count: float = 1.0,
) -> HomogeneousTwoPartResult:
    """Compare uniform pricing vs optimal two-part tariff for identical buyers.

    Under homogeneous linear demand Q = a - b * P, the optimal two-part tariff
    sets usage fee p* = vc and fixed access fee F* = 0.5 * (max_wtp - vc) * Q(vc),
    capturing 100% of total efficient surplus (twice uniform monopoly profit).
    """
    a = _validate_positive("demand_intercept", demand_intercept)
    b = _validate_positive("demand_slope", demand_slope)
    vc = _validate_non_negative("unit_vc", unit_vc)
    n_buyers = _validate_positive("buyer_count", buyer_count)

    max_wtp = a / b
    if vc >= max_wtp:
        raise ValueError(
            f"unit_vc ({vc}) must be strictly less than max_wtp ({max_wtp:.4f})."
        )

    uniform_price = 0.5 * (max_wtp + vc)
    uniform_q = a - b * uniform_price
    uniform_profit_per_buyer = (uniform_price - vc) * uniform_q
    uniform_cs = _linear_cs(a, b, uniform_price)

    efficient_q = a - b * vc
    fixed_fee = 0.5 * (max_wtp - vc) * efficient_q
    uniform_dwl = fixed_fee - uniform_profit_per_buyer - uniform_cs

    total_efficient_surplus = n_buyers * fixed_fee
    uniform_total_profit = n_buyers * uniform_profit_per_buyer
    two_part_total_profit = n_buyers * fixed_fee

    return HomogeneousTwoPartResult(
        demand_intercept=a,
        demand_slope=b,
        max_wtp=max_wtp,
        unit_vc=vc,
        buyer_count=n_buyers,
        uniform_price=uniform_price,
        uniform_qty_per_buyer=uniform_q,
        uniform_total_profit=uniform_total_profit,
        uniform_cs_per_buyer=uniform_cs,
        uniform_dwl_per_buyer=uniform_dwl,
        uniform_surplus_capture_pct=(uniform_total_profit / total_efficient_surplus) * 100.0,
        two_part_usage_fee=vc,
        two_part_fixed_fee=fixed_fee,
        two_part_qty_per_buyer=efficient_q,
        two_part_total_profit=two_part_total_profit,
        two_part_surplus_capture_pct=100.0,
        total_efficient_surplus=total_efficient_surplus,
    )


def _optimal_uniform_two_segment(
    n_l: float,
    a_l: float,
    b_l: float,
    n_h: float,
    a_h: float,
    b_h: float,
    vc: float,
) -> tuple[float, float]:
    """Find exact uniform monopoly price and profit across two linear demand segments."""
    p_max_l = a_l / b_l
    p_max_h = a_h / b_h
    p_low_choke = min(p_max_l, p_max_h)
    p_high_choke = max(p_max_l, p_max_h)

    candidates: list[float] = [vc, p_low_choke, p_high_choke]

    # Region 1: both segments active on [vc, p_low_choke].
    agg_a = n_l * a_l + n_h * a_h
    agg_b = n_l * b_l + n_h * b_h
    p_both = 0.5 * (agg_a / agg_b + vc)
    if vc <= p_both <= p_low_choke:
        candidates.append(p_both)

    # Region 2: only higher-choke segment active on [p_low_choke, p_high_choke].
    p_single = 0.5 * (p_max_h + vc) if p_max_h > p_max_l else 0.5 * (p_max_l + vc)
    if p_low_choke <= p_single <= p_high_choke:
        candidates.append(p_single)

    best_p = vc
    best_prof = -1.0
    for price in candidates:
        q_tot = n_l * _linear_q(a_l, b_l, price) + n_h * _linear_q(a_h, b_h, price)
        prof = (price - vc) * q_tot
        if prof > best_prof:
            best_prof = prof
            best_p = price
    return best_p, best_prof


def calculate_two_segment_two_part_tariff(
    light_count: float,
    light_a: float,
    light_b: float,
    heavy_count: float,
    heavy_a: float,
    heavy_b: float,
    unit_vc: float,
) -> TwoSegmentTwoPartResult:
    """Optimize a single two-part tariff (F, p) for light and heavy buyer segments."""
    n_l = _validate_positive("light_count", light_count)
    a_l = _validate_positive("light_a", light_a)
    b_l = _validate_positive("light_b", light_b)
    n_h = _validate_positive("heavy_count", heavy_count)
    a_h = _validate_positive("heavy_a", heavy_a)
    b_h = _validate_positive("heavy_b", heavy_b)
    vc = _validate_non_negative("unit_vc", unit_vc)

    p_max_l = a_l / b_l
    p_max_h = a_h / b_h
    if vc >= p_max_l or vc >= p_max_h:
        raise ValueError("unit_vc must be strictly below choke price for both segments.")

    cs_l_at_vc = _linear_cs(a_l, b_l, vc)
    cs_h_at_vc = _linear_cs(a_h, b_h, vc)
    total_efficient_surplus = n_l * cs_l_at_vc + n_h * cs_h_at_vc

    uniform_price, uniform_profit = _optimal_uniform_two_segment(
        n_l, a_l, b_l, n_h, a_h, b_h, vc
    )

    # Strategy A: Serve only the segment with strictly higher CS at p = vc.
    if cs_h_at_vc >= cs_l_at_vc:
        single_seg_fee = cs_h_at_vc
        single_seg_profit = n_h * cs_h_at_vc
        single_seg_label = "Heavy Segment Only"
    else:
        single_seg_fee = cs_l_at_vc
        single_seg_profit = n_l * cs_l_at_vc
        single_seg_label = "Light Segment Only"

    # Strategy B: Serve both segments with F(p) = min(CS_L(p), CS_H(p)) on [0.0, min(p_max)].
    p_upper = min(p_max_l, p_max_h)
    both_candidates: list[float] = [0.0, vc, p_upper]

    # Critical point assuming Light is the binding CS constraint.
    denom_l = (n_l - n_h) * b_l + 2.0 * n_h * b_h
    if abs(denom_l) > 1e-12:
        p_crit_l = (n_h * (a_h - a_l) + (n_l * b_l + n_h * b_h) * vc) / denom_l
        if 0.0 < p_crit_l < p_upper:
            both_candidates.append(p_crit_l)

    # Critical point assuming Heavy is the binding CS constraint (in case CS curves cross).
    denom_h = (n_h - n_l) * b_h + 2.0 * n_l * b_l
    if abs(denom_h) > 1e-12:
        p_crit_h = (n_l * (a_l - a_h) + (n_l * b_l + n_h * b_h) * vc) / denom_h
        if 0.0 < p_crit_h < p_upper:
            both_candidates.append(p_crit_h)

    # Any price where CS_L(p) == CS_H(p) (i.e., (a_l - b_l*p)/sqrt(b_l) == (a_h - b_h*p)/sqrt(b_h)).
    s_l = math.sqrt(b_l)
    s_h = math.sqrt(b_h)
    slope_diff = s_h - s_l
    if abs(slope_diff) > 1e-12:
        p_cross = (a_h / s_h - a_l / s_l) / slope_diff
        if 0.0 < p_cross < p_upper:
            both_candidates.append(p_cross)

    best_both_p = vc
    best_both_f = min(cs_l_at_vc, cs_h_at_vc)
    best_both_profit = -1.0
    for price in both_candidates:
        fee = min(_linear_cs(a_l, b_l, price), _linear_cs(a_h, b_h, price))
        q_tot = n_l * _linear_q(a_l, b_l, price) + n_h * _linear_q(a_h, b_h, price)
        prof = (n_l + n_h) * fee + (price - vc) * q_tot
        if prof > best_both_profit:
            best_both_profit = prof
            best_both_p = price
            best_both_f = fee

    if best_both_profit >= single_seg_profit - 1e-9:
        optimal_strategy = "Serve Both Segments"
        opt_p = best_both_p
        opt_f = best_both_f
        opt_profit = best_both_profit
    else:
        optimal_strategy = single_seg_label
        opt_p = vc
        opt_f = single_seg_fee
        opt_profit = single_seg_profit

    return TwoSegmentTwoPartResult(
        light_count=n_l,
        light_a=a_l,
        light_b=b_l,
        heavy_count=n_h,
        heavy_a=a_h,
        heavy_b=b_h,
        unit_vc=vc,
        uniform_price=uniform_price,
        uniform_total_profit=uniform_profit,
        uniform_surplus_capture_pct=(uniform_profit / total_efficient_surplus) * 100.0,
        optimal_strategy=optimal_strategy,
        optimal_usage_fee=opt_p,
        optimal_fixed_fee=opt_f,
        optimal_total_profit=opt_profit,
        serve_both_usage_fee=best_both_p,
        serve_both_fixed_fee=best_both_f,
        serve_both_profit=best_both_profit,
        single_segment_fixed_fee=single_seg_fee,
        single_segment_profit=single_seg_profit,
        total_efficient_surplus=total_efficient_surplus,
        two_part_surplus_capture_pct=(opt_profit / total_efficient_surplus) * 100.0,
    )


def plot_two_part_tariff(
    homogeneous: HomogeneousTwoPartResult,
    two_segment: TwoSegmentTwoPartResult,
    output_path: str | Path = "Two_Part_Tariff_Graph.png",
) -> Path:
    """Plot homogeneous surplus capture and two-segment two-part tariff profit curve."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    fig = plt.figure(figsize=(13.0, 5.0))

    # Left panel: Homogeneous demand surplus capture
    ax1 = fig.add_subplot(1, 2, 1)
    q_grid = np.linspace(0.0, homogeneous.demand_intercept, 200)
    p_grid = (homogeneous.demand_intercept - q_grid) / homogeneous.demand_slope
    ax1.plot(q_grid, p_grid, color="#1f77b4", linewidth=2.2, label="Demand Curve")
    ax1.axhline(
        homogeneous.unit_vc,
        color="#333333",
        linestyle="--",
        linewidth=1.3,
        label=f"Marginal Cost (p* = ${homogeneous.unit_vc:,.2f})",
    )

    q_eff = np.linspace(0.0, homogeneous.two_part_qty_per_buyer, 100)
    p_eff = (homogeneous.demand_intercept - q_eff) / homogeneous.demand_slope
    ax1.fill_between(
        q_eff,
        homogeneous.unit_vc,
        p_eff,
        color="#c6dbef",
        alpha=0.55,
        label=f"Two-Part Fixed Fee F* = ${homogeneous.two_part_fixed_fee:,.0f}",
    )

    q_uni = np.linspace(0.0, homogeneous.uniform_qty_per_buyer, 50)
    uni_per_buyer = homogeneous.uniform_total_profit / homogeneous.buyer_count
    ax1.fill_between(
        q_uni,
        homogeneous.unit_vc,
        homogeneous.uniform_price,
        color="#1f77b4",
        alpha=0.45,
        label=f"Uniform Profit = ${uni_per_buyer:,.0f}",
    )

    ax1.set_title("Homogeneous Demand: 100% Surplus Capture")
    ax1.set_xlabel("Quantity per Buyer")
    ax1.set_ylabel("Price ($)")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    # Right panel: Two-segment profit vs usage fee p
    ax2 = fig.add_subplot(1, 2, 2)
    p_upper = min(
        two_segment.light_a / two_segment.light_b,
        two_segment.heavy_a / two_segment.heavy_b,
    )
    p_lower = (
        0.0
        if min(two_segment.optimal_usage_fee, two_segment.serve_both_usage_fee)
        < two_segment.unit_vc
        else min(two_segment.unit_vc, two_segment.optimal_usage_fee)
    )
    p_vals = np.linspace(p_lower, p_upper, 200)
    both_profits = np.array(
        [
            (two_segment.light_count + two_segment.heavy_count)
            * min(
                _linear_cs(two_segment.light_a, two_segment.light_b, float(p)),
                _linear_cs(two_segment.heavy_a, two_segment.heavy_b, float(p)),
            )
            + (float(p) - two_segment.unit_vc)
            * (
                two_segment.light_count
                * _linear_q(two_segment.light_a, two_segment.light_b, float(p))
                + two_segment.heavy_count
                * _linear_q(two_segment.heavy_a, two_segment.heavy_b, float(p))
            )
            for p in p_vals
        ]
    )

    ax2.plot(p_vals, both_profits, color="#2ca02c", linewidth=2.2, label="Serve-Both Profit(p)")
    ax2.axhline(
        two_segment.single_segment_profit,
        color="#ff7f0e",
        linestyle="--",
        linewidth=1.5,
        label=f"Single-Segment Profit = ${two_segment.single_segment_profit:,.0f}",
    )
    ax2.axhline(
        two_segment.uniform_total_profit,
        color="#7f7f7f",
        linestyle=":",
        linewidth=1.5,
        label=f"Uniform Monopoly Profit = ${two_segment.uniform_total_profit:,.0f}",
    )
    opt_label = (
        f"Optimal (p*=${two_segment.optimal_usage_fee:,.2f}, "
        f"F*=${two_segment.optimal_fixed_fee:,.0f})"
    )
    ax2.scatter(
        [two_segment.optimal_usage_fee],
        [two_segment.optimal_total_profit],
        color="#d62728",
        s=65,
        zorder=6,
        label=opt_label,
    )
    ax2.set_title(f"Two-Segment Tariff ({two_segment.optimal_strategy})")
    ax2.set_xlabel("Usage Fee p ($)")
    ax2.set_ylabel("Total Contribution Profit ($)")
    ax2.legend(loc="best", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Two-Part Tariff Surplus-Capture Optimizer", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Optimize two-part tariffs under homogeneous and two-segment linear demand."
    )
    parser.add_argument(
        "--demand_a", type=float, default=100.0, help="Homogeneous demand intercept"
    )
    parser.add_argument("--demand_b", type=float, default=2.0, help="Homogeneous demand slope")
    parser.add_argument("--unit_vc", type=float, default=10.0, help="Unit variable cost ($)")
    parser.add_argument("--buyer_count", type=float, default=1.0, help="Homogeneous buyer count")
    parser.add_argument("--light_count", type=float, default=400.0, help="Light segment count")
    parser.add_argument("--light_a", type=float, default=60.0, help="Light segment intercept")
    parser.add_argument("--light_b", type=float, default=2.0, help="Light segment slope")
    parser.add_argument("--heavy_count", type=float, default=100.0, help="Heavy segment count")
    parser.add_argument("--heavy_a", type=float, default=100.0, help="Heavy segment intercept")
    parser.add_argument("--heavy_b", type=float, default=2.0, help="Heavy segment slope")
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Two_Part_Tariff_Graph.png"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    hom = calculate_homogeneous_two_part_tariff(
        demand_intercept=args.demand_a,
        demand_slope=args.demand_b,
        unit_vc=args.unit_vc,
        buyer_count=args.buyer_count,
    )
    two = calculate_two_segment_two_part_tariff(
        light_count=args.light_count,
        light_a=args.light_a,
        light_b=args.light_b,
        heavy_count=args.heavy_count,
        heavy_a=args.heavy_a,
        heavy_b=args.heavy_b,
        unit_vc=args.unit_vc,
    )

    print(f"Homogeneous Uniform Price: ${hom.uniform_price:,.2f}")
    print(f"Homogeneous Uniform Profit: ${hom.uniform_total_profit:,.2f}")
    print(f"Homogeneous Uniform Surplus Capture: {hom.uniform_surplus_capture_pct:.2f}%")
    print(f"Homogeneous Two-Part Usage Fee (p*): ${hom.two_part_usage_fee:,.2f}")
    print(f"Homogeneous Two-Part Fixed Fee (F*): ${hom.two_part_fixed_fee:,.2f}")
    print(f"Homogeneous Two-Part Profit: ${hom.two_part_total_profit:,.2f}")
    print(f"Homogeneous Two-Part Surplus Capture: {hom.two_part_surplus_capture_pct:.2f}%")
    print(f"Two-Segment Uniform Price: ${two.uniform_price:,.2f}")
    print(f"Two-Segment Uniform Profit: ${two.uniform_total_profit:,.2f}")
    print(f"Two-Segment Optimal Strategy: {two.optimal_strategy}")
    print(f"Two-Segment Optimal Usage Fee (p*): ${two.optimal_usage_fee:,.2f}")
    print(f"Two-Segment Optimal Fixed Fee (F*): ${two.optimal_fixed_fee:,.2f}")
    print(f"Two-Segment Optimal Profit: ${two.optimal_total_profit:,.2f}")
    print(f"Two-Segment Surplus Capture: {two.two_part_surplus_capture_pct:.2f}%")

    if not args.no_plot:
        out_path = plot_two_part_tariff(hom, two)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
