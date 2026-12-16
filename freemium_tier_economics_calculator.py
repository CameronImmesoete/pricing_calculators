"""Freemium cell economics, SaaS ARPPU/ARPU, and ad-supported tier calculator.

Models freemium unit economics via the Freemium Cell (1 paying user plus
(1 - c)/c free users), incorporating paid subscription margins, free-tier
serving costs, monthly churn CLV, ad-supported tier monetization, and direct
comparison against a pure-subscription baseline. Standalone and Pyodide-ready.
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
class FreemiumEconomicsResult:
    """Complete freemium cell, ARPU/ARPPU, ad-tier, and pure-sub baseline output."""

    total_users: float
    paid_conversion_pct: float
    paid_users: float
    free_users: float
    cell_size: float
    free_users_per_paid: float
    paid_price: float
    paid_vc: float
    free_vc: float
    monthly_churn_pct: float
    monthly_discount_rate_pct: float
    ad_cpm: float
    ads_per_free_user_per_month: float
    ad_rev_share_pct: float
    ad_revenue_per_free_user: float
    ad_revenue_per_user: float
    arppu: float
    subscription_arpu: float
    arpu: float
    monthly_net_cell_contribution: float
    cell_clv: float
    total_monthly_revenue: float
    total_monthly_vc: float
    total_monthly_contribution: float
    freemium_net_margin_pct: float
    pure_sub_monthly_revenue: float
    pure_sub_monthly_contribution: float
    pure_sub_net_margin_pct: float
    net_margin_delta_pct: float
    monthly_contribution_delta: float
    breakeven_conversion_pct: float | None


def calculate_freemium_economics(
    total_users: float,
    paid_conversion_pct: float,
    paid_price: float,
    paid_vc: float,
    free_vc: float,
    monthly_churn_pct: float,
    ad_cpm: float = 6.0,
    ads_per_free_user_per_month: float = 50.0,
    ad_rev_share_pct: float = 70.0,
    monthly_discount_rate_pct: float = 0.0,
) -> FreemiumEconomicsResult:
    """Compute Freemium Cell contribution, cell CLV, ARPU, ARPPU, and margin deltas."""
    users = _validate_positive("total_users", total_users)
    conv_pct = _validate_positive("paid_conversion_pct", paid_conversion_pct)
    if conv_pct > 100.0:
        raise ValueError(f"paid_conversion_pct must be in (0, 100], got {conv_pct}.")

    price = _validate_non_negative("paid_price", paid_price)
    vc_paid = _validate_non_negative("paid_vc", paid_vc)
    vc_free = _validate_non_negative("free_vc", free_vc)

    churn_pct = _validate_positive("monthly_churn_pct", monthly_churn_pct)
    if churn_pct > 100.0:
        raise ValueError(f"monthly_churn_pct must be in (0, 100], got {churn_pct}.")

    cpm = _validate_non_negative("ad_cpm", ad_cpm)
    ads_per_month = _validate_non_negative(
        "ads_per_free_user_per_month", ads_per_free_user_per_month
    )
    rev_share_pct = _validate_non_negative("ad_rev_share_pct", ad_rev_share_pct)
    if rev_share_pct > 100.0:
        raise ValueError(f"ad_rev_share_pct must be in [0, 100], got {rev_share_pct}.")

    disc_pct = _validate_non_negative("monthly_discount_rate_pct", monthly_discount_rate_pct)

    conv = conv_pct / 100.0
    churn = churn_pct / 100.0
    disc = disc_pct / 100.0
    rev_share = rev_share_pct / 100.0

    paid_users = users * conv
    free_users = users * (1.0 - conv)
    cell_size = 1.0 / conv
    free_per_paid = cell_size - 1.0

    ad_rev_per_free = (cpm / 1000.0) * ads_per_month * rev_share
    ad_rev_per_user = (1.0 - conv) * ad_rev_per_free

    arppu = price
    sub_arpu = conv * price
    arpu = sub_arpu + ad_rev_per_user

    paid_unit_margin = price - vc_paid
    free_unit_margin = ad_rev_per_free - vc_free
    monthly_net_cell_contrib = paid_unit_margin + free_per_paid * free_unit_margin
    cell_clv = monthly_net_cell_contrib / (churn + disc)

    total_monthly_rev = users * arpu
    total_monthly_vc = paid_users * vc_paid + free_users * vc_free
    total_monthly_contrib = total_monthly_rev - total_monthly_vc
    freemium_net_margin_pct = (
        (total_monthly_contrib / total_monthly_rev) * 100.0 if total_monthly_rev > 0.0 else 0.0
    )

    pure_sub_rev = paid_users * price
    pure_sub_contrib = paid_users * paid_unit_margin
    pure_sub_margin_pct = (pure_sub_contrib / pure_sub_rev) * 100.0 if pure_sub_rev > 0.0 else 0.0

    net_margin_delta_pct = freemium_net_margin_pct - pure_sub_margin_pct
    monthly_contrib_delta = total_monthly_contrib - pure_sub_contrib

    breakeven_conv_pct: float | None
    if paid_unit_margin <= 0.0:
        breakeven_conv_pct = None
    elif free_unit_margin >= 0.0:
        breakeven_conv_pct = 0.0
    else:
        breakeven_conv_pct = (-free_unit_margin / (paid_unit_margin - free_unit_margin)) * 100.0

    return FreemiumEconomicsResult(
        total_users=users,
        paid_conversion_pct=conv_pct,
        paid_users=paid_users,
        free_users=free_users,
        cell_size=cell_size,
        free_users_per_paid=free_per_paid,
        paid_price=price,
        paid_vc=vc_paid,
        free_vc=vc_free,
        monthly_churn_pct=churn_pct,
        monthly_discount_rate_pct=disc_pct,
        ad_cpm=cpm,
        ads_per_free_user_per_month=ads_per_month,
        ad_rev_share_pct=rev_share_pct,
        ad_revenue_per_free_user=ad_rev_per_free,
        ad_revenue_per_user=ad_rev_per_user,
        arppu=arppu,
        subscription_arpu=sub_arpu,
        arpu=arpu,
        monthly_net_cell_contribution=monthly_net_cell_contrib,
        cell_clv=cell_clv,
        total_monthly_revenue=total_monthly_rev,
        total_monthly_vc=total_monthly_vc,
        total_monthly_contribution=total_monthly_contrib,
        freemium_net_margin_pct=freemium_net_margin_pct,
        pure_sub_monthly_revenue=pure_sub_rev,
        pure_sub_monthly_contribution=pure_sub_contrib,
        pure_sub_net_margin_pct=pure_sub_margin_pct,
        net_margin_delta_pct=net_margin_delta_pct,
        monthly_contribution_delta=monthly_contrib_delta,
        breakeven_conversion_pct=breakeven_conv_pct,
    )


def plot_freemium_economics(
    result: FreemiumEconomicsResult,
    output_path: str | Path = "Freemium_Tier_Economics_Graph.png",
) -> Path:
    """Plot cell contribution sensitivity to conversion rate and baseline margin comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    fig = plt.figure(figsize=(13.0, 5.0))

    # Left panel: Monthly Net Cell Contribution vs Paid Conversion Rate
    ax1 = fig.add_subplot(1, 2, 1)
    max_conv = max(15.0, min(100.0, result.paid_conversion_pct * 2.5))
    conv_grid = np.linspace(0.5, max_conv, 200)
    paid_margin = result.paid_price - result.paid_vc
    free_margin = result.ad_revenue_per_free_user - result.free_vc
    cell_contrib_curve = paid_margin + ((100.0 / conv_grid) - 1.0) * free_margin

    ax1.plot(
        conv_grid,
        cell_contrib_curve,
        color="#1f77b4",
        linewidth=2.2,
        label="Monthly Net Cell Contribution",
    )
    ax1.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0)
    ax1.scatter(
        [result.paid_conversion_pct],
        [result.monthly_net_cell_contribution],
        color="#d62728",
        s=60,
        zorder=5,
        label=(
            f"Current ({result.paid_conversion_pct:.1f}%): "
            f"${result.monthly_net_cell_contribution:,.2f}/mo"
        ),
    )
    if (
        result.breakeven_conversion_pct is not None
        and 0.0 < result.breakeven_conversion_pct <= max_conv
    ):
        ax1.axvline(
            result.breakeven_conversion_pct,
            color="#ff7f0e",
            linestyle=":",
            linewidth=1.5,
            label=f"Break-Even Conversion = {result.breakeven_conversion_pct:.2f}%",
        )
    ax1.set_title("Freemium Cell Monthly Contribution vs Conversion Rate")
    ax1.set_xlabel("Paid Conversion Rate (%)")
    ax1.set_ylabel("Monthly Net Cell Contribution ($)")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, alpha=0.3)

    # Right panel: Freemium vs Pure Subscription monthly totals
    ax2 = fig.add_subplot(1, 2, 2)
    categories = ["Freemium + Ads", "Pure Subscription"]
    revenues = [result.total_monthly_revenue, result.pure_sub_monthly_revenue]
    contribs = [result.total_monthly_contribution, result.pure_sub_monthly_contribution]

    x = np.arange(len(categories))
    width = 0.34
    ax2.bar(x - width / 2, revenues, width, color="#aec7e8", label="Monthly Revenue")
    ax2.bar(x + width / 2, contribs, width, color="#2ca02c", label="Monthly Net Contribution")
    for idx, val in enumerate(contribs):
        margin_txt = (
            result.freemium_net_margin_pct if idx == 0 else result.pure_sub_net_margin_pct
        )
        ax2.text(
            x[idx] + width / 2,
            max(0.0, val),
            f"${val:,.0f}\n({margin_txt:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(categories)
    ax2.set_ylabel("Monthly Dollars ($)")
    ax2.set_title("Monthly Economics vs Pure-Subscription Baseline")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Freemium Cell Economics & Ad-Supported Tier Analysis",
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
        description="Compute freemium cell economics, ARPU/ARPPU, ad revenue, and margin deltas."
    )
    parser.add_argument("--total_users", type=float, default=100000.0, help="Total active users")
    parser.add_argument(
        "--paid_conversion_pct", type=float, default=5.0, help="Paid conversion rate (%%)"
    )
    parser.add_argument("--paid_price", type=float, default=15.0, help="Paid monthly price ($)")
    parser.add_argument("--paid_vc", type=float, default=2.0, help="Paid user monthly VC ($)")
    parser.add_argument("--free_vc", type=float, default=0.40, help="Free user monthly VC ($)")
    parser.add_argument("--monthly_churn_pct", type=float, default=4.0, help="Monthly churn (%%)")
    parser.add_argument(
        "--ad_cpm", type=float, default=6.0, help="Ad CPM ($ per 1,000 impressions)"
    )
    parser.add_argument(
        "--ads_per_free_user_per_month",
        type=float,
        default=50.0,
        help="Monthly ad impressions per free user",
    )
    parser.add_argument(
        "--ad_rev_share_pct",
        type=float,
        default=70.0,
        help="Platform retained share of gross ad revenue (%%)",
    )
    parser.add_argument(
        "--monthly_discount_rate_pct",
        type=float,
        default=0.0,
        help="Optional monthly discount rate for CLV (%%)",
    )
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Freemium_Tier_Economics_Graph.png"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    res = calculate_freemium_economics(
        total_users=args.total_users,
        paid_conversion_pct=args.paid_conversion_pct,
        paid_price=args.paid_price,
        paid_vc=args.paid_vc,
        free_vc=args.free_vc,
        monthly_churn_pct=args.monthly_churn_pct,
        ad_cpm=args.ad_cpm,
        ads_per_free_user_per_month=args.ads_per_free_user_per_month,
        ad_rev_share_pct=args.ad_rev_share_pct,
        monthly_discount_rate_pct=args.monthly_discount_rate_pct,
    )

    print(f"Freemium Cell Size (1 / conversion): {res.cell_size:.2f} users")
    print(f"Free Users per Paid User: {res.free_users_per_paid:.2f}")
    print(f"Ad Revenue per Free User: ${res.ad_revenue_per_free_user:,.4f}/mo")
    print(f"Blended Ad Revenue per User: ${res.ad_revenue_per_user:,.4f}/mo")
    print(f"ARPPU (Monthly): ${res.arppu:,.2f}")
    print(f"ARPU (Monthly Blended): ${res.arpu:,.4f}")
    print(f"Monthly Net Cell Contribution: ${res.monthly_net_cell_contribution:,.2f}")
    print(f"Freemium Cell CLV: ${res.cell_clv:,.2f}")
    print(f"Freemium Net Margin: {res.freemium_net_margin_pct:.2f}%")
    print(f"Pure-Subscription Baseline Net Margin: {res.pure_sub_net_margin_pct:.2f}%")
    print(f"Net Margin Delta vs Pure Subscription: {res.net_margin_delta_pct:+.2f} pp")
    print(
        f"Monthly Contribution Delta vs Pure Subscription: ${res.monthly_contribution_delta:+,.2f}"
    )
    if res.breakeven_conversion_pct is not None:
        print(f"Break-Even Paid Conversion Rate: {res.breakeven_conversion_pct:.2f}%")

    if not args.no_plot:
        out_path = plot_freemium_economics(res)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
