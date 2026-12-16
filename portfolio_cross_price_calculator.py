"""Portfolio cross-price calculator for complementary and substitute products.

Optimizes focal product pricing under linear demand when sales either pull
through complementary products (attach rate) or cannibalize an existing
substitute product. Standalone and Pyodide-ready.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

RelationshipMode = Literal["complement", "substitute"]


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
class PortfolioPricingResult:
    """Comparison of standalone vs portfolio-adjusted pricing for a focal product."""

    relationship: RelationshipMode
    demand_intercept: float
    demand_slope: float
    max_wtp: float
    focal_vc: float
    cross_rate: float
    related_margin: float
    effective_vc: float
    standalone_price: float
    standalone_quantity: float
    standalone_focal_profit: float
    standalone_cross_effect: float
    standalone_portfolio_profit: float
    portfolio_price: float
    portfolio_quantity: float
    portfolio_focal_profit: float
    portfolio_cross_effect: float
    portfolio_total_profit: float
    portfolio_profit_gain: float
    price_floored_at_zero: bool


def calculate_portfolio_pricing(
    demand_intercept: float,
    demand_slope: float,
    focal_vc: float,
    cross_rate: float,
    related_margin: float,
    relationship: RelationshipMode = "complement",
) -> PortfolioPricingResult:
    """Optimize focal product price accounting for complement pull-through or substitution.

    Args:
        demand_intercept: Linear demand intercept ``a`` in ``Q = a - b * P``.
        demand_slope: Linear demand slope ``b`` (> 0).
        focal_vc: Standalone unit variable cost of the focal product (>= 0).
        cross_rate: Attach rate (complement) or cannibalization rate (substitute), >= 0.
        related_margin: Unit contribution margin of the related product (>= 0).
        relationship: Either ``"complement"`` or ``"substitute"``.
    """
    if relationship not in ("complement", "substitute"):
        raise ValueError(
            f"relationship must be 'complement' or 'substitute', got {relationship!r}."
        )

    a = _validate_positive("demand_intercept", demand_intercept)
    b = _validate_positive("demand_slope", demand_slope)
    vc = _validate_non_negative("focal_vc", focal_vc)
    rate = _validate_non_negative("cross_rate", cross_rate)
    margin = _validate_non_negative("related_margin", related_margin)

    max_wtp = a / b
    if vc >= max_wtp:
        raise ValueError(
            f"focal_vc ({vc}) must be strictly less than max_wtp ({max_wtp:.4f})."
        )

    sign = 1.0 if relationship == "complement" else -1.0
    cross_unit_effect = sign * rate * margin
    effective_vc = vc - cross_unit_effect

    standalone_price = 0.5 * (max_wtp + vc)
    standalone_quantity = a - b * standalone_price
    standalone_focal_profit = (standalone_price - vc) * standalone_quantity
    standalone_cross_effect = cross_unit_effect * standalone_quantity
    standalone_portfolio_profit = standalone_focal_profit + standalone_cross_effect

    price_floored_at_zero = False
    if effective_vc >= max_wtp:
        portfolio_price = max_wtp
        portfolio_quantity = 0.0
    else:
        unconstrained_price = 0.5 * (max_wtp + effective_vc)
        if unconstrained_price < 0.0:
            portfolio_price = 0.0
            price_floored_at_zero = True
        else:
            portfolio_price = unconstrained_price
        portfolio_quantity = a - b * portfolio_price

    portfolio_focal_profit = (portfolio_price - vc) * portfolio_quantity
    portfolio_cross_effect = cross_unit_effect * portfolio_quantity
    portfolio_total_profit = portfolio_focal_profit + portfolio_cross_effect
    portfolio_profit_gain = portfolio_total_profit - standalone_portfolio_profit

    return PortfolioPricingResult(
        relationship=relationship,
        demand_intercept=a,
        demand_slope=b,
        max_wtp=max_wtp,
        focal_vc=vc,
        cross_rate=rate,
        related_margin=margin,
        effective_vc=effective_vc,
        standalone_price=standalone_price,
        standalone_quantity=standalone_quantity,
        standalone_focal_profit=standalone_focal_profit,
        standalone_cross_effect=standalone_cross_effect,
        standalone_portfolio_profit=standalone_portfolio_profit,
        portfolio_price=portfolio_price,
        portfolio_quantity=portfolio_quantity,
        portfolio_focal_profit=portfolio_focal_profit,
        portfolio_cross_effect=portfolio_cross_effect,
        portfolio_total_profit=portfolio_total_profit,
        portfolio_profit_gain=portfolio_profit_gain,
        price_floored_at_zero=price_floored_at_zero,
    )


def plot_portfolio_pricing(
    result: PortfolioPricingResult,
    output_path: str | Path = "Portfolio_Cross_Price_Graph.png",
) -> Path:
    """Plot focal profit and total portfolio profit vs focal price."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    prices = np.linspace(0.0, result.max_wtp, 250)
    quantities = result.demand_intercept - result.demand_slope * prices
    focal_profits = (prices - result.focal_vc) * quantities
    portfolio_profits = (prices - result.effective_vc) * quantities

    fig = plt.figure(figsize=(8.5, 5.2))
    ax = fig.add_subplot(1, 1, 1)

    ax.plot(prices, focal_profits, color="#1f77b4", linewidth=2.0, label="Focal Product Profit")
    ax.plot(
        prices,
        portfolio_profits,
        color="#2ca02c",
        linewidth=2.3,
        label=f"Total Portfolio Profit ({result.relationship})",
    )
    ax.axhline(0.0, color="#666666", linewidth=0.8)

    ax.axvline(
        result.standalone_price,
        color="#1f77b4",
        linestyle="--",
        linewidth=1.2,
        label=f"Standalone Optimal P* = ${result.standalone_price:,.2f}",
    )
    ax.axvline(
        result.portfolio_price,
        color="#d62728",
        linestyle="--",
        linewidth=1.4,
        label=f"Portfolio Optimal P* = ${result.portfolio_price:,.2f}",
    )

    ax.scatter(
        [result.standalone_price],
        [result.standalone_portfolio_profit],
        color="#1f77b4",
        zorder=5,
    )
    ax.scatter(
        [result.portfolio_price],
        [result.portfolio_total_profit],
        color="#d62728",
        zorder=6,
    )

    ax.set_title(
        f"Portfolio Cross-Price Optimization ({result.relationship.title()} Effect)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Focal Product Price ($)")
    ax.set_ylabel("Contribution Profit ($)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Optimize focal product pricing for complementary or substitute portfolios."
    )
    parser.add_argument(
        "--relationship",
        choices=("complement", "substitute"),
        default="complement",
        help="Cross-product relationship type",
    )
    parser.add_argument(
        "--demand_intercept", type=float, default=1000.0, help="Linear demand intercept a"
    )
    parser.add_argument(
        "--demand_slope", type=float, default=5.0, help="Linear demand slope b (> 0)"
    )
    parser.add_argument(
        "--focal_vc", type=float, default=60.0, help="Focal product unit variable cost ($)"
    )
    parser.add_argument(
        "--cross_rate",
        type=float,
        default=2.0,
        help="Attach rate (complement) or cannibalization rate (substitute)",
    )
    parser.add_argument(
        "--related_margin",
        type=float,
        default=25.0,
        help="Unit contribution margin of related product ($)",
    )
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Portfolio_Cross_Price_Graph.png"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    res = calculate_portfolio_pricing(
        demand_intercept=args.demand_intercept,
        demand_slope=args.demand_slope,
        focal_vc=args.focal_vc,
        cross_rate=args.cross_rate,
        related_margin=args.related_margin,
        relationship=args.relationship,
    )

    print(f"Relationship Mode: {res.relationship}")
    print(f"Focal Max WTP: ${res.max_wtp:,.2f}")
    print(f"Standalone Unit VC: ${res.focal_vc:,.2f}")
    print(f"Effective Portfolio VC: ${res.effective_vc:,.2f}")
    print(f"Standalone Optimal Price: ${res.standalone_price:,.2f}")
    print(f"Standalone Quantity: {res.standalone_quantity:,.2f}")
    print(f"Standalone Focal Profit: ${res.standalone_focal_profit:,.2f}")
    print(f"Standalone Portfolio Profit: ${res.standalone_portfolio_profit:,.2f}")
    print(f"Portfolio Optimal Price: ${res.portfolio_price:,.2f}")
    print(f"Portfolio Quantity: {res.portfolio_quantity:,.2f}")
    print(f"Portfolio Focal Profit: ${res.portfolio_focal_profit:,.2f}")
    print(f"Portfolio Cross-Product Effect: ${res.portfolio_cross_effect:,.2f}")
    print(f"Portfolio Total Profit: ${res.portfolio_total_profit:,.2f}")
    print(f"Portfolio Profit Lift vs Standalone: ${res.portfolio_profit_gain:,.2f}")

    if not args.no_plot:
        out_path = plot_portfolio_pricing(res)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
