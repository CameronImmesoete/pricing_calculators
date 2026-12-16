"""Competitive bidding, second-price ad auction CPC, and HHI merger calculator.

Combines three competitive pricing models:
(a) Expected-profit-maximizing bid under a logistic win-probability curve,
(b) Generalized Second-Price (GSP) ad auction cost-per-click calculation, and
(c) Pre-merger HHI, post-merger HHI, and Delta HHI concentration diagnostics.
Standalone and Pyodide-ready.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MARKET_SHARES: tuple[float, ...] = (28.0, 22.0, 20.0, 15.0, 10.0, 5.0)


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


def _parse_float_csv(raw: str) -> list[float]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("Comma-separated numeric list cannot be empty.")
    return [float(part) for part in parts]


def logistic_win_probability(bid: float, bid_midpoint: float, bid_slope: float) -> float:
    """Evaluate logistic win probability P(win | b) = 1 / (1 + exp(slope * (b - midpoint)))."""
    exponent = bid_slope * (bid - bid_midpoint)
    if exponent >= 700.0:
        return 0.0
    if exponent <= -700.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(exponent))


@dataclass(frozen=True)
class LogisticBidResult:
    """Expected-profit-maximizing bid under a logistic win-probability model."""

    bid_cost: float
    bid_midpoint: float
    bid_slope: float
    optimal_bid: float
    win_probability_at_opt: float
    profit_if_won: float
    expected_profit_at_opt: float
    markup_over_cost_pct: float


@dataclass(frozen=True)
class GSPAuctionResult:
    """Generalized Second-Price (GSP) ad auction clearing CPC output."""

    bid_self: float
    qs_self: float
    bid_next: float
    qs_next: float
    increment: float
    ad_rank_self: float
    ad_rank_next: float
    clearing_cpc: float
    actual_cpc: float
    savings_vs_max_bid: float


@dataclass(frozen=True)
class HHIMergerResult:
    """Pre-merger and post-merger Herfindahl-Hirschman Index concentration result."""

    market_shares: tuple[float, ...]
    merging_indices: tuple[int, int]
    pre_merger_hhi: float
    delta_hhi: float
    post_merger_hhi: float
    pre_concentration_tier: str
    post_concentration_tier: str
    merger_scrutiny_flag: str


def calculate_optimal_logistic_bid(
    bid_cost: float,
    bid_midpoint: float,
    bid_slope: float,
) -> LogisticBidResult:
    """Find exact bid b* maximizing E[pi(b)] = P(win | b) * (b - cost).

    The first-order condition reduces to
    g(b) = slope * (b - cost) - 1 - exp(-slope * (b - mid)) = 0.
    Because g'(b) > 0 everywhere on R, g(b) has a unique global root strictly
    above cost + 1/slope.
    """
    cost = _validate_non_negative("bid_cost", bid_cost)
    mid = _validate_positive("bid_midpoint", bid_midpoint)
    slope = _validate_positive("bid_slope", bid_slope)

    def _foc(bid: float) -> float:
        neg_arg = -slope * (bid - mid)
        exp_term = math.exp(min(neg_arg, 700.0))
        return slope * (bid - cost) - 1.0 - exp_term

    lo = cost + 1.0 / slope
    hi = max(lo + 1.0 / slope, mid + 1.0 / slope)
    while _foc(hi) <= 0.0:
        hi = lo + 2.0 * (hi - lo)

    for _ in range(100):
        mid_b = 0.5 * (lo + hi)
        if _foc(mid_b) < 0.0:
            lo = mid_b
        else:
            hi = mid_b
        if (hi - lo) <= 1e-13 * max(1.0, abs(mid_b)):
            break

    opt_bid = 0.5 * (lo + hi)
    win_prob = logistic_win_probability(opt_bid, mid, slope)
    profit_if_won = opt_bid - cost
    exp_profit = win_prob * profit_if_won
    markup_pct = ((opt_bid - cost) / cost) * 100.0 if cost > 0.0 else float("inf")

    return LogisticBidResult(
        bid_cost=cost,
        bid_midpoint=mid,
        bid_slope=slope,
        optimal_bid=opt_bid,
        win_probability_at_opt=win_prob,
        profit_if_won=profit_if_won,
        expected_profit_at_opt=exp_profit,
        markup_over_cost_pct=markup_pct,
    )


def calculate_gsp_auction_cpc(
    bid_self: float,
    qs_self: float,
    bid_next: float,
    qs_next: float,
    increment: float = 0.01,
) -> GSPAuctionResult:
    """Compute GSP ad auction CPC = bid_next * qs_next / qs_self + increment."""
    b_self = _validate_positive("bid_self", bid_self)
    q_self = _validate_positive("qs_self", qs_self)
    b_next = _validate_positive("bid_next", bid_next)
    q_next = _validate_positive("qs_next", qs_next)
    inc = _validate_non_negative("increment", increment)

    ad_rank_self = b_self * q_self
    ad_rank_next = b_next * q_next
    if ad_rank_self < ad_rank_next - 1e-12:
        raise ValueError(
            f"Focal ad rank ({ad_rank_self:.4f}) must be at least next competitor's "
            f"ad rank ({ad_rank_next:.4f}) to win the slot."
        )

    clearing_cpc = (b_next * q_next) / q_self + inc
    actual_cpc = min(b_self, clearing_cpc)
    savings = b_self - actual_cpc

    return GSPAuctionResult(
        bid_self=b_self,
        qs_self=q_self,
        bid_next=b_next,
        qs_next=q_next,
        increment=inc,
        ad_rank_self=ad_rank_self,
        ad_rank_next=ad_rank_next,
        clearing_cpc=clearing_cpc,
        actual_cpc=actual_cpc,
        savings_vs_max_bid=savings,
    )


def _classify_hhi(hhi: float) -> str:
    """Classify HHI under the 2023 DOJ/FTC Horizontal Merger Guidelines."""
    if hhi < 1000.0:
        return "Unconcentrated"
    if hhi <= 1800.0:
        return "Moderately Concentrated"
    return "Highly Concentrated"


def calculate_hhi_merger(
    market_shares: Sequence[float],
    merging_indices: tuple[int, int] = (0, 1),
) -> HHIMergerResult:
    """Compute pre-merger HHI, post-merger HHI, and Delta HHI = 2 * s1 * s2."""
    if len(market_shares) < 2:
        raise ValueError("market_shares must include at least 2 firms.")

    cleaned: list[float] = []
    for idx, share in enumerate(market_shares):
        cleaned.append(_validate_positive(f"market_shares[{idx}]", share))

    share_sum = sum(cleaned)
    if not math.isclose(share_sum, 100.0, rel_tol=0.0, abs_tol=1e-4):
        raise ValueError(f"market_shares must sum to 100.0%, got {share_sum:.4f}%.")

    i1, i2 = merging_indices
    n = len(cleaned)
    if not (0 <= i1 < n and 0 <= i2 < n) or i1 == i2:
        raise ValueError(
            f"merging_indices must be two distinct valid indices in [0, {n - 1}], got {(i1, i2)}."
        )

    pre_hhi = sum(s * s for s in cleaned)
    delta_hhi = 2.0 * cleaned[i1] * cleaned[i2]
    post_hhi = pre_hhi + delta_hhi
    combined_share = cleaned[i1] + cleaned[i2]

    pre_tier = _classify_hhi(pre_hhi)
    post_tier = _classify_hhi(post_hhi)

    if post_hhi > 1800.0 and delta_hhi > 100.0:
        scrutiny = (
            "Presumptively Anticompetitive "
            "(2023 Guidelines: Post-HHI > 1,800 and Delta HHI > 100)"
        )
    elif combined_share > 30.0 and delta_hhi > 100.0:
        scrutiny = (
            "Presumptively Anticompetitive "
            "(2023 Guidelines: Combined Share > 30% and Delta HHI > 100)"
        )
    elif post_hhi >= 1000.0 and delta_hhi > 100.0:
        scrutiny = (
            "Elevated Scrutiny (2023 Guidelines: Post-HHI >= 1,000 and Delta HHI > 100)"
        )
    else:
        scrutiny = "Low Concentration Concern"

    return HHIMergerResult(
        market_shares=tuple(cleaned),
        merging_indices=(i1, i2),
        pre_merger_hhi=pre_hhi,
        delta_hhi=delta_hhi,
        post_merger_hhi=post_hhi,
        pre_concentration_tier=pre_tier,
        post_concentration_tier=post_tier,
        merger_scrutiny_flag=scrutiny,
    )


def plot_competitive_bidding_and_hhi(
    bid_result: LogisticBidResult,
    hhi_result: HHIMergerResult,
    output_path: str | Path = "Competitive_Bidding_Graph.png",
) -> Path:
    """Plot expected profit bidding curve with win probability and HHI merger impact."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    fig = plt.figure(figsize=(13.0, 5.0))

    # Left panel: Bidding expected profit + win probability
    ax1 = fig.add_subplot(1, 2, 1)
    span = max(3.5 / bid_result.bid_slope, abs(bid_result.optimal_bid - bid_result.bid_cost) * 2.2)
    b_lo = bid_result.bid_cost
    b_hi = max(bid_result.optimal_bid + span, bid_result.bid_midpoint + span)
    bids = np.linspace(b_lo, b_hi, 250)
    win_probs = np.array(
        [
            logistic_win_probability(float(b), bid_result.bid_midpoint, bid_result.bid_slope)
            for b in bids
        ]
    )
    exp_profits = win_probs * (bids - bid_result.bid_cost)

    ax1.plot(bids, exp_profits, color="#1f77b4", linewidth=2.2, label="Expected Profit E[pi(b)]")
    ax1.axvline(bid_result.optimal_bid, color="#d62728", linestyle="--", linewidth=1.3)
    ax1.scatter(
        [bid_result.optimal_bid],
        [bid_result.expected_profit_at_opt],
        color="#d62728",
        s=60,
        zorder=6,
        label=(
            f"b* = ${bid_result.optimal_bid:,.2f}, "
            f"E[pi*] = ${bid_result.expected_profit_at_opt:,.2f}"
        ),
    )
    ax1.set_xlabel("Submitted Bid ($)")
    ax1.set_ylabel("Expected Profit ($)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_title("Expected-Value Competitive Bidding Curve")
    ax1.grid(True, alpha=0.3)

    ax1_twin = ax1.twinx()
    ax1_twin.plot(
        bids,
        win_probs * 100.0,
        color="#ff7f0e",
        linestyle=":",
        linewidth=1.8,
        label="Win Probability (%)",
    )
    ax1_twin.set_ylabel("Win Probability (%)", color="#ff7f0e")
    ax1_twin.tick_params(axis="y", labelcolor="#ff7f0e")
    ax1_twin.set_ylim(0.0, 105.0)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Right panel: Pre vs Post Merger HHI
    ax2 = fig.add_subplot(1, 2, 2)
    labels = ["Pre-Merger HHI", "Post-Merger HHI"]
    values = [hhi_result.pre_merger_hhi, hhi_result.post_merger_hhi]
    colors = ["#4c78a8", "#e45756"]
    bars = ax2.bar(labels, values, width=0.45, color=colors)
    ax2.axhline(
        1000.0, color="#2ca02c", linestyle="--", linewidth=1.2, label="1,000 Threshold (2023)"
    )
    ax2.axhline(
        1800.0, color="#d62728", linestyle="--", linewidth=1.2, label="1,800 Threshold (2023)"
    )

    for bar, val in zip(bars, values, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax2.set_title(f"Horizontal Merger Concentration (Delta HHI = +{hhi_result.delta_hhi:,.0f})")
    ax2.set_ylabel("HHI Score (0 to 10,000)")
    ax2.set_ylim(0.0, max(2200.0, hhi_result.post_merger_hhi * 1.18))
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(
        "Competitive Bidding Optimization & Merger HHI Concentration",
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
        description="Compute logistic optimal bid, GSP ad auction CPC, and HHI merger impact."
    )
    parser.add_argument("--bid_cost", type=float, default=100.0, help="Project cost c ($)")
    parser.add_argument(
        "--bid_midpoint", type=float, default=130.0, help="50%% win-probability bid ($)"
    )
    parser.add_argument(
        "--bid_slope", type=float, default=0.12, help="Logistic win-curve steepness (> 0)"
    )
    parser.add_argument("--bid_self", type=float, default=4.00, help="Focal max CPC bid ($)")
    parser.add_argument("--qs_self", type=float, default=8.0, help="Focal quality score (> 0)")
    parser.add_argument("--bid_next", type=float, default=3.00, help="Next competitor max bid ($)")
    parser.add_argument(
        "--qs_next", type=float, default=6.0, help="Next competitor quality score (> 0)"
    )
    parser.add_argument(
        "--market_shares",
        type=str,
        default=",".join(str(x) for x in DEFAULT_MARKET_SHARES),
        help="Comma-separated firm market shares summing to 100",
    )
    parser.add_argument(
        "--merge_idx_1", type=int, default=0, help="0-based index of first merging firm"
    )
    parser.add_argument(
        "--merge_idx_2", type=int, default=1, help="0-based index of second merging firm"
    )
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Competitive_Bidding_Graph.png"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    bid_res = calculate_optimal_logistic_bid(args.bid_cost, args.bid_midpoint, args.bid_slope)
    gsp_res = calculate_gsp_auction_cpc(
        args.bid_self, args.qs_self, args.bid_next, args.qs_next
    )
    hhi_res = calculate_hhi_merger(
        _parse_float_csv(args.market_shares), (args.merge_idx_1, args.merge_idx_2)
    )

    print(f"Optimal Logistic Bid (b*): ${bid_res.optimal_bid:,.2f}")
    print(f"Win Probability at Optimal Bid: {bid_res.win_probability_at_opt * 100.0:.2f}%")
    print(f"Profit if Won: ${bid_res.profit_if_won:,.2f}")
    print(f"Maximum Expected Profit: ${bid_res.expected_profit_at_opt:,.2f}")
    print(f"GSP Focal Ad Rank: {gsp_res.ad_rank_self:.2f}")
    print(f"GSP Next Competitor Ad Rank: {gsp_res.ad_rank_next:.2f}")
    print(f"GSP Clearing CPC: ${gsp_res.clearing_cpc:,.4f}")
    print(f"GSP Actual CPC Paid: ${gsp_res.actual_cpc:,.4f}")
    print(f"GSP Savings vs Max Bid: ${gsp_res.savings_vs_max_bid:,.4f}")
    print(f"Pre-Merger HHI: {hhi_res.pre_merger_hhi:,.2f} ({hhi_res.pre_concentration_tier})")
    print(f"Delta HHI (2 * s1 * s2): {hhi_res.delta_hhi:+,.2f}")
    print(
        f"Post-Merger HHI: {hhi_res.post_merger_hhi:,.2f} ({hhi_res.post_concentration_tier})"
    )
    print(f"Merger Scrutiny Assessment: {hhi_res.merger_scrutiny_flag}")

    if not args.no_plot:
        out_path = plot_competitive_bidding_and_hhi(bid_res, hhi_res)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
