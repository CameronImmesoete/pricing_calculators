"""Optimal price calculator across linear, isoelastic, and semi-log demand forms.

Computes profit-maximizing prices under three standard demand specifications,
arc price elasticity between two price-quantity observations, and a Lerner
Index markup diagnostic. Standalone and Pyodide-ready.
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
class LinearDemandResult:
    """Optimal pricing outcome for linear demand Q = a - b * P."""

    demand_intercept: float
    demand_slope: float
    max_wtp: float
    unit_vc: float
    optimal_price: float
    optimal_quantity: float
    max_profit: float
    point_elasticity_at_opt: float
    lerner_index_at_opt: float


@dataclass(frozen=True)
class IsoelasticDemandResult:
    """Optimal pricing outcome for constant-elasticity demand Q = k * P^epsilon."""

    demand_scale: float
    elasticity: float
    unit_vc: float
    markup_multiplier: float
    optimal_price: float
    optimal_quantity: float
    max_profit: float
    lerner_index_at_opt: float


@dataclass(frozen=True)
class SemiLogDemandResult:
    """Optimal pricing outcome for semi-log demand ln(Q) = a - b * P."""

    log_intercept: float
    price_slope: float
    unit_vc: float
    optimal_price: float
    optimal_quantity: float
    max_profit: float
    point_elasticity_at_opt: float
    lerner_index_at_opt: float


@dataclass(frozen=True)
class LernerDiagnosticResult:
    """Lerner Index optimality diagnostic at an observed price and elasticity."""

    current_price: float
    unit_vc: float
    elasticity: float
    actual_lerner_index: float
    target_inverse_elasticity: float
    recommendation: str
    implied_isoelastic_price: float | None


def calculate_linear_optimal_price(
    demand_intercept: float,
    demand_slope: float,
    unit_vc: float,
) -> LinearDemandResult:
    """Compute optimal price P* = 0.5 * (max_wtp + vc) for linear demand Q = a - b * P."""
    a = _validate_positive("demand_intercept", demand_intercept)
    b = _validate_positive("demand_slope", demand_slope)
    vc = _validate_non_negative("unit_vc", unit_vc)

    max_wtp = a / b
    if vc >= max_wtp:
        raise ValueError(
            f"unit_vc ({vc}) must be strictly less than max_wtp ({max_wtp:.4f}) "
            "for positive profitable demand."
        )

    optimal_price = 0.5 * (max_wtp + vc)
    optimal_quantity = a - b * optimal_price
    max_profit = (optimal_price - vc) * optimal_quantity
    point_elasticity = -b * (optimal_price / optimal_quantity)
    lerner_index = (optimal_price - vc) / optimal_price

    return LinearDemandResult(
        demand_intercept=a,
        demand_slope=b,
        max_wtp=max_wtp,
        unit_vc=vc,
        optimal_price=optimal_price,
        optimal_quantity=optimal_quantity,
        max_profit=max_profit,
        point_elasticity_at_opt=point_elasticity,
        lerner_index_at_opt=lerner_index,
    )


def calculate_isoelastic_optimal_price(
    demand_scale: float,
    elasticity: float,
    unit_vc: float,
) -> IsoelasticDemandResult:
    """Compute optimal price P* = vc / (1 + 1/epsilon) for Q = k * P^epsilon."""
    scale = _validate_positive("demand_scale", demand_scale)
    eps = _validate_finite("elasticity", elasticity)
    vc = _validate_positive("unit_vc", unit_vc)

    if eps >= -1.0:
        raise ValueError(
            f"elasticity must be strictly less than -1.0 for a finite optimum, got {eps}."
        )

    markup_multiplier = 1.0 / (1.0 + 1.0 / eps)
    optimal_price = vc * markup_multiplier
    try:
        optimal_quantity = scale * (optimal_price**eps)
        max_profit = (optimal_price - vc) * optimal_quantity
    except OverflowError as exc:
        raise ValueError(
            "Isoelastic parameters produce an overflowing quantity or profit at optimal price."
        ) from exc
    if not (math.isfinite(optimal_quantity) and math.isfinite(max_profit)):
        raise ValueError(
            "Isoelastic parameters produce a non-finite quantity or profit at optimal price."
        )
    lerner_index = (optimal_price - vc) / optimal_price

    return IsoelasticDemandResult(
        demand_scale=scale,
        elasticity=eps,
        unit_vc=vc,
        markup_multiplier=markup_multiplier,
        optimal_price=optimal_price,
        optimal_quantity=optimal_quantity,
        max_profit=max_profit,
        lerner_index_at_opt=lerner_index,
    )


def calculate_semilog_optimal_price(
    log_intercept: float,
    price_slope: float,
    unit_vc: float,
) -> SemiLogDemandResult:
    """Compute optimal price P* = vc + 1/b for semi-log demand ln(Q) = a - b * P."""
    a = _validate_finite("log_intercept", log_intercept)
    b = _validate_positive("price_slope", price_slope)
    vc = _validate_non_negative("unit_vc", unit_vc)

    optimal_price = vc + 1.0 / b
    exponent = a - b * optimal_price
    if exponent > 700.0:
        raise ValueError("log_intercept produces overflowing quantity at optimal price.")

    optimal_quantity = math.exp(exponent)
    max_profit = (optimal_price - vc) * optimal_quantity
    point_elasticity = -b * optimal_price
    lerner_index = (optimal_price - vc) / optimal_price

    return SemiLogDemandResult(
        log_intercept=a,
        price_slope=b,
        unit_vc=vc,
        optimal_price=optimal_price,
        optimal_quantity=optimal_quantity,
        max_profit=max_profit,
        point_elasticity_at_opt=point_elasticity,
        lerner_index_at_opt=lerner_index,
    )


def calculate_arc_elasticity(
    price_1: float,
    quantity_1: float,
    price_2: float,
    quantity_2: float,
) -> float:
    """Compute midpoint arc price elasticity between (P1, Q1) and (P2, Q2)."""
    p1 = _validate_positive("price_1", price_1)
    q1 = _validate_positive("quantity_1", quantity_1)
    p2 = _validate_positive("price_2", price_2)
    q2 = _validate_positive("quantity_2", quantity_2)

    if math.isclose(p1, p2, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("price_1 and price_2 must differ to compute arc price elasticity.")

    return ((q2 - q1) / (p2 - p1)) * ((p1 + p2) / (q1 + q2))


def calculate_lerner_diagnostic(
    current_price: float,
    unit_vc: float,
    elasticity: float,
) -> LernerDiagnosticResult:
    """Compare observed Lerner Index (P - VC)/P against optimal -1/epsilon."""
    price = _validate_positive("current_price", current_price)
    vc = _validate_non_negative("unit_vc", unit_vc)
    eps = _validate_finite("elasticity", elasticity)
    if eps >= 0.0:
        raise ValueError(f"elasticity must be strictly negative, got {eps}.")

    actual_lerner = (price - vc) / price
    target_inverse = -1.0 / eps

    if math.isclose(actual_lerner, target_inverse, rel_tol=1e-6, abs_tol=1e-6):
        recommendation = "Optimal"
    elif actual_lerner < target_inverse:
        recommendation = "Raise Price"
    else:
        recommendation = "Lower Price"

    implied_price: float | None = None
    if eps < -1.0 and vc > 0.0:
        implied_price = vc / (1.0 + 1.0 / eps)

    return LernerDiagnosticResult(
        current_price=price,
        unit_vc=vc,
        elasticity=eps,
        actual_lerner_index=actual_lerner,
        target_inverse_elasticity=target_inverse,
        recommendation=recommendation,
        implied_isoelastic_price=implied_price,
    )


def plot_optimal_price_demand(
    linear: LinearDemandResult,
    isoelastic: IsoelasticDemandResult,
    semilog: SemiLogDemandResult,
    output_path: str | Path = "Optimal_Price_Demand_Graph.png",
) -> Path:
    """Plot contribution profit curves and optimal prices for all three demand forms."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    fig = plt.figure(figsize=(14, 4.8))

    ax1 = fig.add_subplot(1, 3, 1)
    p_lin = np.linspace(linear.unit_vc, linear.max_wtp, 200)
    prof_lin = (p_lin - linear.unit_vc) * (linear.demand_intercept - linear.demand_slope * p_lin)
    ax1.plot(p_lin, prof_lin, color="#1f77b4", linewidth=2.0, label="Contribution")
    ax1.axvline(linear.optimal_price, color="#d62728", linestyle="--", linewidth=1.3)
    ax1.scatter([linear.optimal_price], [linear.max_profit], color="#d62728", zorder=5)
    ax1.set_title("Linear Demand: Q = a - bP")
    ax1.set_xlabel("Price ($)")
    ax1.set_ylabel("Contribution Profit ($)")
    ax1.annotate(
        f"P* = ${linear.optimal_price:,.2f}\nMax = ${linear.max_profit:,.0f}",
        xy=(linear.optimal_price, linear.max_profit),
        xytext=(0.06, 0.80),
        textcoords="axes fraction",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9},
    )
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(1, 3, 2)
    p_iso_lo = max(isoelastic.unit_vc, isoelastic.optimal_price * 0.55)
    p_iso_hi = isoelastic.optimal_price * 2.2
    p_iso = np.linspace(p_iso_lo, p_iso_hi, 200)
    prof_iso = (
        (p_iso - isoelastic.unit_vc) * isoelastic.demand_scale * (p_iso**isoelastic.elasticity)
    )
    ax2.plot(p_iso, prof_iso, color="#2ca02c", linewidth=2.0, label="Contribution")
    ax2.axvline(isoelastic.optimal_price, color="#d62728", linestyle="--", linewidth=1.3)
    ax2.scatter([isoelastic.optimal_price], [isoelastic.max_profit], color="#d62728", zorder=5)
    ax2.set_title(f"Constant Elasticity (eps = {isoelastic.elasticity:.2f})")
    ax2.set_xlabel("Price ($)")
    ax2.set_ylabel("Contribution Profit ($)")
    ax2.annotate(
        f"P* = ${isoelastic.optimal_price:,.2f}\nMax = ${isoelastic.max_profit:,.0f}",
        xy=(isoelastic.optimal_price, isoelastic.max_profit),
        xytext=(0.45, 0.80),
        textcoords="axes fraction",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9},
    )
    ax2.grid(True, alpha=0.3)

    ax3 = fig.add_subplot(1, 3, 3)
    p_semi_hi = semilog.unit_vc + 4.0 / semilog.price_slope
    p_semi = np.linspace(semilog.unit_vc, p_semi_hi, 200)
    prof_semi = (p_semi - semilog.unit_vc) * np.exp(
        semilog.log_intercept - semilog.price_slope * p_semi
    )
    ax3.plot(p_semi, prof_semi, color="#9467bd", linewidth=2.0, label="Contribution")
    ax3.axvline(semilog.optimal_price, color="#d62728", linestyle="--", linewidth=1.3)
    ax3.scatter([semilog.optimal_price], [semilog.max_profit], color="#d62728", zorder=5)
    ax3.set_title("Semi-Log Demand: ln(Q) = a - bP")
    ax3.set_xlabel("Price ($)")
    ax3.set_ylabel("Contribution Profit ($)")
    ax3.annotate(
        f"P* = ${semilog.optimal_price:,.2f}\nMax = ${semilog.max_profit:,.0f}",
        xy=(semilog.optimal_price, semilog.max_profit),
        xytext=(0.45, 0.80),
        textcoords="axes fraction",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.9},
    )
    ax3.grid(True, alpha=0.3)

    fig.suptitle("Optimal Pricing Across Demand Functional Forms", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Compute optimal prices under linear, isoelastic, and semi-log demand, "
            "arc elasticity, and Lerner Index diagnostics."
        )
    )
    parser.add_argument("--linear_a", type=float, default=1000.0, help="Linear demand intercept a")
    parser.add_argument("--linear_b", type=float, default=10.0, help="Linear demand slope b")
    parser.add_argument("--unit_vc", type=float, default=20.0, help="Unit variable cost ($)")
    parser.add_argument(
        "--iso_scale", type=float, default=500000.0, help="Isoelastic demand scale factor k"
    )
    parser.add_argument(
        "--iso_elasticity",
        type=float,
        default=-2.5,
        help="Constant price elasticity epsilon (< -1)",
    )
    parser.add_argument(
        "--semilog_a", type=float, default=8.0, help="Semi-log demand intercept a in ln(Q)=a-bP"
    )
    parser.add_argument(
        "--semilog_b", type=float, default=0.05, help="Semi-log price slope b (> 0)"
    )
    parser.add_argument("--obs_p1", type=float, default=50.0, help="Arc elasticity price 1 ($)")
    parser.add_argument("--obs_q1", type=float, default=500.0, help="Arc elasticity quantity 1")
    parser.add_argument("--obs_p2", type=float, default=60.0, help="Arc elasticity price 2 ($)")
    parser.add_argument("--obs_q2", type=float, default=400.0, help="Arc elasticity quantity 2")
    parser.add_argument(
        "--current_price", type=float, default=50.0, help="Current price for Lerner diagnostic ($)"
    )
    parser.add_argument(
        "--current_elasticity",
        type=float,
        default=-2.0,
        help="Estimated price elasticity at current price (< 0)",
    )
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Optimal_Price_Demand_Graph.png"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)

    lin = calculate_linear_optimal_price(args.linear_a, args.linear_b, args.unit_vc)
    iso = calculate_isoelastic_optimal_price(args.iso_scale, args.iso_elasticity, args.unit_vc)
    semi = calculate_semilog_optimal_price(args.semilog_a, args.semilog_b, args.unit_vc)
    arc_eps = calculate_arc_elasticity(args.obs_p1, args.obs_q1, args.obs_p2, args.obs_q2)
    lerner = calculate_lerner_diagnostic(args.current_price, args.unit_vc, args.current_elasticity)

    print(f"Linear Demand Max WTP: ${lin.max_wtp:,.2f}")
    print(f"Linear Optimal Price: ${lin.optimal_price:,.2f}")
    print(f"Linear Optimal Quantity: {lin.optimal_quantity:,.2f}")
    print(f"Linear Max Profit: ${lin.max_profit:,.2f}")
    print(f"Linear Lerner Index at Optimum: {lin.lerner_index_at_opt:.4f}")
    print(f"Isoelastic Markup Multiplier: {iso.markup_multiplier:.4f}")
    print(f"Isoelastic Optimal Price: ${iso.optimal_price:,.2f}")
    print(f"Isoelastic Optimal Quantity: {iso.optimal_quantity:,.2f}")
    print(f"Isoelastic Max Profit: ${iso.max_profit:,.2f}")
    print(f"Semi-Log Optimal Price: ${semi.optimal_price:,.2f}")
    print(f"Semi-Log Optimal Quantity: {semi.optimal_quantity:,.2f}")
    print(f"Semi-Log Max Profit: ${semi.max_profit:,.2f}")
    print(f"Arc Price Elasticity: {arc_eps:.4f}")
    print(f"Current Lerner Index: {lerner.actual_lerner_index:.4f}")
    print(f"Target Inverse Elasticity (-1/eps): {lerner.target_inverse_elasticity:.4f}")
    print(f"Lerner Pricing Diagnostic: {lerner.recommendation}")
    if lerner.implied_isoelastic_price is not None:
        print(f"Implied Isoelastic Optimal Price: ${lerner.implied_isoelastic_price:,.2f}")

    if not args.no_plot:
        out_path = plot_optimal_price_demand(lin, iso, semi)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
