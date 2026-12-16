"""Promotion break-even volume and contribution indifference calculator.

Computes required percentage volume increase for price cuts (baseline,
variable-cost reduced, and loss-leader complement pull-through) and maximum
tolerable percentage volume loss for price increases with optional internal
substitution. Standalone and Pyodide-ready.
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


@dataclass(frozen=True)
class PromotionBreakevenResult:
    """Break-even volume indifference metrics across pricing change scenarios."""

    baseline_price: float
    baseline_vc: float
    baseline_ucm: float
    baseline_margin_pct: float
    price_cut: float
    vc_change: float
    attach_rate: float
    complement_margin: float
    price_increase: float
    sub_rate: float
    sub_margin: float
    standard_cut_breakeven_pct: float | None
    vc_adjusted_cut_breakeven_pct: float | None
    complement_cut_breakeven_pct: float | None
    standard_increase_max_loss_pct: float
    substitute_increase_max_loss_pct: float


def _optional_cut_breakeven_pct(
    unit_contribution_margin: float,
    price_cut: float,
    vc_change: float = 0.0,
    cross_margin_effect: float = 0.0,
) -> float | None:
    """Return break-even volume lift (%) for a cut, or None if effective unit margin <= 0."""
    adjusted_margin = unit_contribution_margin + price_cut - vc_change + cross_margin_effect
    if adjusted_margin <= 0.0:
        return None
    return (
        calculate_breakeven_volume_change(
            unit_contribution_margin,
            price_cut,
            vc_change=vc_change,
            cross_margin_effect=cross_margin_effect,
        )
        * 100.0
    )


def calculate_breakeven_volume_change(
    unit_contribution_margin: float,
    price_change: float,
    vc_change: float = 0.0,
    cross_margin_effect: float = 0.0,
) -> float:
    """Compute fractional break-even volume change (-dP + dVC) / (UCM + dP - dVC + cross).

    Positive result indicates required fractional volume increase (e.g. 0.25 = +25%).
    Negative result indicates maximum tolerable fractional volume drop (e.g. -0.20 = -20%).
    """
    ucm = _validate_positive("unit_contribution_margin", unit_contribution_margin)
    dp = _validate_finite("price_change", price_change)
    dvc = _validate_finite("vc_change", vc_change)
    cross = _validate_finite("cross_margin_effect", cross_margin_effect)

    adjusted_margin = ucm + dp - dvc + cross
    if adjusted_margin <= 0.0:
        raise ValueError(
            f"Adjusted effective unit margin ({adjusted_margin:.4f}) must be strictly positive "
            "for break-even volume to exist."
        )

    return (-dp + dvc) / adjusted_margin


def calculate_promotion_breakeven(
    baseline_price: float,
    baseline_vc: float,
    price_cut: float,
    vc_change: float = 0.0,
    attach_rate: float = 0.0,
    complement_margin: float = 0.0,
    price_increase: float = 10.0,
    sub_rate: float = 0.0,
    sub_margin: float = 0.0,
) -> PromotionBreakevenResult:
    """Evaluate all four break-even promotion and price-increase indifference formulas."""
    price = _validate_positive("baseline_price", baseline_price)
    vc = _validate_non_negative("baseline_vc", baseline_vc)
    ucm = price - vc
    if ucm <= 0.0:
        raise ValueError(
            f"baseline_price ({price}) must exceed baseline_vc ({vc}) for positive UCM."
        )

    cut = _validate_finite("price_cut", price_cut)
    if cut >= 0.0:
        raise ValueError(f"price_cut must be strictly negative (e.g. -10.0), got {cut}.")
    if price + cut < 0.0:
        raise ValueError("Promoted price (baseline_price + price_cut) cannot be negative.")

    dvc = _validate_finite("vc_change", vc_change)
    if vc + dvc < 0.0:
        raise ValueError("Adjusted variable cost (baseline_vc + vc_change) cannot be negative.")

    attach = _validate_non_negative("attach_rate", attach_rate)
    comp_margin = _validate_non_negative("complement_margin", complement_margin)

    hike = _validate_positive("price_increase", price_increase)
    sub_r = _validate_non_negative("sub_rate", sub_rate)
    if sub_r > 1.0:
        raise ValueError(f"sub_rate must be in [0, 1], got {sub_r}.")
    sub_m = _validate_non_negative("sub_margin", sub_margin)

    standard_cut = _optional_cut_breakeven_pct(ucm, cut)
    vc_adjusted_cut = _optional_cut_breakeven_pct(ucm, cut, vc_change=dvc)
    complement_cut = _optional_cut_breakeven_pct(
        ucm, cut, cross_margin_effect=attach * comp_margin
    )
    standard_hike = calculate_breakeven_volume_change(ucm, hike) * 100.0
    sub_effect = sub_r * sub_m
    if sub_effect >= ucm:
        substitute_hike = -100.0
    else:
        substitute_hike = (
            calculate_breakeven_volume_change(ucm, hike, cross_margin_effect=-sub_effect) * 100.0
        )

    return PromotionBreakevenResult(
        baseline_price=price,
        baseline_vc=vc,
        baseline_ucm=ucm,
        baseline_margin_pct=(ucm / price) * 100.0,
        price_cut=cut,
        vc_change=dvc,
        attach_rate=attach,
        complement_margin=comp_margin,
        price_increase=hike,
        sub_rate=sub_r,
        sub_margin=sub_m,
        standard_cut_breakeven_pct=standard_cut,
        vc_adjusted_cut_breakeven_pct=vc_adjusted_cut,
        complement_cut_breakeven_pct=complement_cut,
        standard_increase_max_loss_pct=standard_hike,
        substitute_increase_max_loss_pct=substitute_hike,
    )


def plot_promotion_breakeven(
    result: PromotionBreakevenResult,
    output_path: str | Path = "Promotion_Breakeven_Graph.png",
) -> Path:
    """Plot price-cut break-even curves and price-increase volume loss tolerances."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    fig = plt.figure(figsize=(12.5, 4.8))

    ax1 = fig.add_subplot(1, 2, 1)
    default_max_cut = min(result.baseline_ucm * 0.72, result.baseline_price * 0.6)
    has_finite_cut = any(
        val is not None
        for val in (
            result.standard_cut_breakeven_pct,
            result.vc_adjusted_cut_breakeven_pct,
            result.complement_cut_breakeven_pct,
        )
    )
    max_safe_cut = default_max_cut
    if has_finite_cut:
        max_safe_cut = min(
            result.baseline_price,
            max(default_max_cut, abs(result.price_cut) * 1.05),
        )
    cuts = np.linspace(0.0, max_safe_cut, 160)
    cut_pct = (cuts / result.baseline_price) * 100.0

    std_cap = (
        max(default_max_cut, abs(result.price_cut))
        if result.standard_cut_breakeven_pct is not None
        else default_max_cut
    )
    std_denom = result.baseline_ucm - cuts
    std_mask = (std_denom > 1e-6) & (cuts <= std_cap + 1e-9)

    vc_cap = (
        max(default_max_cut, abs(result.price_cut))
        if result.vc_adjusted_cut_breakeven_pct is not None
        else default_max_cut
    )
    vc_denom = result.baseline_ucm - cuts - result.vc_change
    vc_mask = (vc_denom > 1e-6) & (cuts <= vc_cap + 1e-9)

    comp_cap = (
        max(default_max_cut, abs(result.price_cut))
        if result.complement_cut_breakeven_pct is not None
        else default_max_cut
    )
    comp_effect = result.attach_rate * result.complement_margin
    comp_denom = result.baseline_ucm - cuts + comp_effect
    comp_mask = (comp_denom > 1e-6) & (cuts <= comp_cap + 1e-9)

    if np.any(std_mask):
        std_curve = (cuts[std_mask] / std_denom[std_mask]) * 100.0
        ax1.plot(
            cut_pct[std_mask],
            std_curve,
            color="#1f77b4",
            linewidth=2.0,
            label="Standard Price Cut",
        )
    if np.any(vc_mask):
        vc_curve = ((cuts[vc_mask] + result.vc_change) / vc_denom[vc_mask]) * 100.0
        ax1.plot(
            cut_pct[vc_mask],
            vc_curve,
            color="#2ca02c",
            linewidth=2.0,
            linestyle="--",
            label="With VC Adjustment",
        )
    if np.any(comp_mask):
        comp_curve = (cuts[comp_mask] / comp_denom[comp_mask]) * 100.0
        ax1.plot(
            cut_pct[comp_mask],
            comp_curve,
            color="#ff7f0e",
            linewidth=2.0,
            linestyle="-.",
            label="With Complement Pull-Through",
        )

    cut_point_pct = (-result.price_cut / result.baseline_price) * 100.0
    if result.standard_cut_breakeven_pct is not None:
        ax1.scatter(
            [cut_point_pct], [result.standard_cut_breakeven_pct], color="#1f77b4", zorder=5
        )
    if result.vc_adjusted_cut_breakeven_pct is not None:
        ax1.scatter(
            [cut_point_pct], [result.vc_adjusted_cut_breakeven_pct], color="#2ca02c", zorder=5
        )
    if result.complement_cut_breakeven_pct is not None:
        ax1.scatter(
            [cut_point_pct], [result.complement_cut_breakeven_pct], color="#ff7f0e", zorder=5
        )
    ax1.set_title("Price Cut: Required Volume Increase")
    ax1.set_xlabel("Price Cut Magnitude (% of Baseline Price)")
    ax1.set_ylabel("Required Volume Increase (%)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2)
    max_hike = max(result.price_increase * 2.0, result.baseline_price * 0.35)
    hikes = np.linspace(0.0, max_hike, 160)
    hike_pct = (hikes / result.baseline_price) * 100.0

    std_loss = (hikes / (result.baseline_ucm + hikes)) * 100.0
    sub_effect = result.sub_rate * result.sub_margin

    ax2.plot(hike_pct, std_loss, color="#1f77b4", linewidth=2.0, label="Standalone Price Increase")
    if sub_effect >= result.baseline_ucm:
        sub_loss = np.full_like(hikes, 100.0)
        ax2.plot(
            hike_pct,
            sub_loss,
            color="#d62728",
            linewidth=2.0,
            linestyle="--",
            label="With Internal Substitution",
        )
    else:
        sub_denom = result.baseline_ucm + hikes - sub_effect
        sub_loss = np.minimum(100.0, (hikes / sub_denom) * 100.0)
        ax2.plot(
            hike_pct,
            sub_loss,
            color="#d62728",
            linewidth=2.0,
            linestyle="--",
            label="With Internal Substitution",
        )

    hike_point_pct = (result.price_increase / result.baseline_price) * 100.0
    ax2.scatter(
        [hike_point_pct], [-result.standard_increase_max_loss_pct], color="#1f77b4", zorder=5
    )
    ax2.scatter(
        [hike_point_pct], [-result.substitute_increase_max_loss_pct], color="#d62728", zorder=5
    )
    ax2.set_title("Price Increase: Max Tolerable Volume Loss")
    ax2.set_xlabel("Price Increase (% of Baseline Price)")
    ax2.set_ylabel("Max Tolerable Volume Loss (%)")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Promotion Break-Even & Indifference Analysis", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Compute break-even volume changes for price cuts and price increases."
    )
    parser.add_argument("--baseline_price", type=float, default=100.0, help="Baseline price ($)")
    parser.add_argument("--baseline_vc", type=float, default=60.0, help="Baseline unit VC ($)")
    parser.add_argument(
        "--price_cut", type=float, default=-10.0, help="Price cut amount (negative $)"
    )
    parser.add_argument(
        "--vc_change",
        type=float,
        default=-3.0,
        help="Unit VC change during promotion (negative for cost reduction)",
    )
    parser.add_argument(
        "--attach_rate", type=float, default=0.5, help="Complementary attach rate per unit"
    )
    parser.add_argument(
        "--complement_margin",
        type=float,
        default=30.0,
        help="Unit contribution margin of complement ($)",
    )
    parser.add_argument(
        "--price_increase", type=float, default=10.0, help="Price increase amount (positive $)"
    )
    parser.add_argument(
        "--sub_rate",
        type=float,
        default=0.4,
        help="Fraction of lost buyers switching to internal substitute [0, 1]",
    )
    parser.add_argument(
        "--sub_margin",
        type=float,
        default=35.0,
        help="Unit contribution margin of internal substitute ($)",
    )
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Promotion_Breakeven_Graph.png"
    )
    return parser


def _format_cut_lift(value: float | None) -> str:
    return (
        "Infeasible (negative unit contribution)"
        if value is None
        else f"{value:+.2f}%"
    )


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    res = calculate_promotion_breakeven(
        baseline_price=args.baseline_price,
        baseline_vc=args.baseline_vc,
        price_cut=args.price_cut,
        vc_change=args.vc_change,
        attach_rate=args.attach_rate,
        complement_margin=args.complement_margin,
        price_increase=args.price_increase,
        sub_rate=args.sub_rate,
        sub_margin=args.sub_margin,
    )

    print(f"Baseline Unit Contribution Margin: ${res.baseline_ucm:,.2f}")
    print(f"Baseline Contribution Margin: {res.baseline_margin_pct:.2f}%")
    print(
        f"Standard Cut Required Volume Lift: {_format_cut_lift(res.standard_cut_breakeven_pct)}"
    )
    print(
        "VC-Adjusted Cut Required Volume Lift: "
        f"{_format_cut_lift(res.vc_adjusted_cut_breakeven_pct)}"
    )
    print(
        "Complement Pull-Through Cut Required Lift: "
        f"{_format_cut_lift(res.complement_cut_breakeven_pct)}"
    )
    print(
        f"Standalone Increase Max Volume Loss: {res.standard_increase_max_loss_pct:.2f}%"
    )
    print(
        "Internal Substitution Increase Max Volume Loss: "
        f"{res.substitute_increase_max_loss_pct:.2f}%"
    )

    if not args.no_plot:
        out_path = plot_promotion_breakeven(res)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
