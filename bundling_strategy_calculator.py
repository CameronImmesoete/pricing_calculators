"""Pure Components vs. Pure Bundling vs. Mixed Bundling profit optimizer.

Computes exact profit-maximizing prices, revenue, total contribution, and
segment purchase assignments across three bundling regimes for three or more
customer segments with additive bundle valuations. Standalone and Pyodide-ready.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

PurchaseChoice = Literal["None", "A", "B", "A+B", "Bundle"]


def _validate_finite(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return float(value)


def _validate_non_negative(name: str, value: float) -> float:
    val = _validate_finite(name, value)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val}.")
    return val


@dataclass(frozen=True)
class CustomerSegment:
    """Customer segment with count and valuations for products A and B."""

    name: str
    size: float
    wtp_a: float
    wtp_b: float


@dataclass(frozen=True)
class RegimeOutcome:
    """Optimal pricing and segment allocation under one bundling regime."""

    regime: str
    price_a: float | None
    price_b: float | None
    price_bundle: float | None
    total_revenue: float
    total_profit: float
    assignments: dict[str, PurchaseChoice]


@dataclass(frozen=True)
class BundlingComparisonResult:
    """Exact comparison across Pure Components, Pure Bundling, and Mixed Bundling."""

    segments: tuple[CustomerSegment, ...]
    vc_a: float
    vc_b: float
    pure_components: RegimeOutcome
    pure_bundling: RegimeOutcome
    mixed_bundling: RegimeOutcome
    best_regime: str


DEFAULT_SEGMENTS: tuple[CustomerSegment, ...] = (
    CustomerSegment(name="Analytics-Focused", size=100.0, wtp_a=90.0, wtp_b=15.0),
    CustomerSegment(name="Balanced", size=100.0, wtp_a=65.0, wtp_b=65.0),
    CustomerSegment(name="Automation-Focused", size=100.0, wtp_a=10.0, wtp_b=95.0),
)


def _validate_segments(segments: Sequence[CustomerSegment]) -> tuple[CustomerSegment, ...]:
    if len(segments) < 3:
        raise ValueError(f"At least 3 customer segments are required, got {len(segments)}.")

    seen_names: set[str] = set()
    validated: list[CustomerSegment] = []
    for seg in segments:
        name = seg.name.strip()
        if not name:
            raise ValueError("Segment name must be non-empty.")
        if name in seen_names:
            raise ValueError(f"Duplicate segment name: {name!r}.")
        seen_names.add(name)

        size = _validate_finite(f"{name}.size", seg.size)
        if size <= 0.0:
            raise ValueError(f"{name}.size must be strictly positive, got {size}.")
        wtp_a = _validate_non_negative(f"{name}.wtp_a", seg.wtp_a)
        wtp_b = _validate_non_negative(f"{name}.wtp_b", seg.wtp_b)
        validated.append(CustomerSegment(name=name, size=size, wtp_a=wtp_a, wtp_b=wtp_b))

    return tuple(validated)


def _evaluate_mixed_menu(
    segments: Sequence[CustomerSegment],
    vc_a: float,
    vc_b: float,
    price_a: float,
    price_b: float,
    price_bundle: float,
) -> tuple[float, float, dict[str, PurchaseChoice]]:
    """Evaluate customer choices, revenue, and profit for a given (p_a, p_b, p_bundle) menu.

    Enforces no-arbitrage by including standalone purchase of both components
    ("A+B") at price_a + price_b alongside the explicit "Bundle" option.
    """
    vc_bundle = vc_a + vc_b
    both_price = price_a + price_b
    total_revenue = 0.0
    total_profit = 0.0
    assignments: dict[str, PurchaseChoice] = {}
    tol = 1e-9

    for seg in segments:
        options: list[tuple[PurchaseChoice, float, float, float]] = [
            ("None", 0.0, 0.0, 0.0),
            ("A", seg.wtp_a - price_a, price_a, price_a - vc_a),
            ("B", seg.wtp_b - price_b, price_b, price_b - vc_b),
            (
                "Bundle",
                (seg.wtp_a + seg.wtp_b) - price_bundle,
                price_bundle,
                price_bundle - vc_bundle,
            ),
            (
                "A+B",
                (seg.wtp_a + seg.wtp_b) - both_price,
                both_price,
                both_price - vc_bundle,
            ),
        ]
        max_surplus = max(opt[1] for opt in options)
        # Mechanism-design tie-breaking: among options within tolerance of maximum
        # consumer surplus, select the firm's highest-contribution option.
        best_opt = max(
            (opt for opt in options if opt[1] >= max_surplus - tol),
            key=lambda opt: (opt[3], opt[2]),
        )
        choice, _surplus, rev_unit, prof_unit = best_opt
        assignments[seg.name] = choice
        total_revenue += seg.size * rev_unit
        total_profit += seg.size * prof_unit

    return total_revenue, total_profit, assignments


def _optimize_pure_components(
    segments: Sequence[CustomerSegment],
    vc_a: float,
    vc_b: float,
    price_out: float,
) -> RegimeOutcome:
    """Find exact optimal standalone prices p_a and p_b for Pure Components."""
    cand_a = sorted({seg.wtp_a for seg in segments} | {price_out})
    best_pa = price_out
    best_prof_a = -1.0
    for pa in cand_a:
        prof = sum(seg.size * (pa - vc_a) for seg in segments if seg.wtp_a >= pa - 1e-9)
        if prof > best_prof_a + 1e-9:
            best_prof_a = prof
            best_pa = pa

    cand_b = sorted({seg.wtp_b for seg in segments} | {price_out})
    best_pb = price_out
    best_prof_b = -1.0
    for pb in cand_b:
        prof = sum(seg.size * (pb - vc_b) for seg in segments if seg.wtp_b >= pb - 1e-9)
        if prof > best_prof_b + 1e-9:
            best_prof_b = prof
            best_pb = pb

    total_revenue = 0.0
    total_profit = 0.0
    assignments: dict[str, PurchaseChoice] = {}
    for seg in segments:
        buys_a = seg.wtp_a >= best_pa - 1e-9 and best_pa < price_out - 1e-9
        buys_b = seg.wtp_b >= best_pb - 1e-9 and best_pb < price_out - 1e-9
        if buys_a and buys_b:
            assignments[seg.name] = "A+B"
            total_revenue += seg.size * (best_pa + best_pb)
            total_profit += seg.size * ((best_pa - vc_a) + (best_pb - vc_b))
        elif buys_a:
            assignments[seg.name] = "A"
            total_revenue += seg.size * best_pa
            total_profit += seg.size * (best_pa - vc_a)
        elif buys_b:
            assignments[seg.name] = "B"
            total_revenue += seg.size * best_pb
            total_profit += seg.size * (best_pb - vc_b)
        else:
            assignments[seg.name] = "None"

    return RegimeOutcome(
        regime="Pure Components",
        price_a=None if best_pa >= price_out - 1e-9 else best_pa,
        price_b=None if best_pb >= price_out - 1e-9 else best_pb,
        price_bundle=None,
        total_revenue=total_revenue,
        total_profit=total_profit,
        assignments=assignments,
    )


def _optimize_pure_bundling(
    segments: Sequence[CustomerSegment],
    vc_a: float,
    vc_b: float,
    price_out: float,
) -> RegimeOutcome:
    """Find exact optimal bundle price for Pure Bundling."""
    vc_bundle = vc_a + vc_b
    cand_bundle = sorted({seg.wtp_a + seg.wtp_b for seg in segments} | {price_out})
    best_pbundle = price_out
    best_profit = -1.0
    for pbundle in cand_bundle:
        prof = sum(
            seg.size * (pbundle - vc_bundle)
            for seg in segments
            if (seg.wtp_a + seg.wtp_b) >= pbundle - 1e-9
        )
        if prof > best_profit + 1e-9:
            best_profit = prof
            best_pbundle = pbundle

    total_revenue = 0.0
    total_profit = 0.0
    assignments: dict[str, PurchaseChoice] = {}
    for seg in segments:
        if best_pbundle < price_out - 1e-9 and (seg.wtp_a + seg.wtp_b) >= best_pbundle - 1e-9:
            assignments[seg.name] = "Bundle"
            total_revenue += seg.size * best_pbundle
            total_profit += seg.size * (best_pbundle - vc_bundle)
        else:
            assignments[seg.name] = "None"

    return RegimeOutcome(
        regime="Pure Bundling",
        price_a=None,
        price_b=None,
        price_bundle=None if best_pbundle >= price_out - 1e-9 else best_pbundle,
        total_revenue=total_revenue,
        total_profit=total_profit,
        assignments=assignments,
    )


def _optimize_mixed_bundling(
    segments: Sequence[CustomerSegment],
    vc_a: float,
    vc_b: float,
    price_out: float,
) -> RegimeOutcome:
    """Find exact optimal (p_a, p_b, p_bundle) menu for Mixed Bundling."""
    best_profit = -1.0
    best_revenue = 0.0
    best_prices = (price_out, price_out, price_out)
    best_assignments: dict[str, PurchaseChoice] = {seg.name: "None" for seg in segments}

    evaluated: set[tuple[float, float, float]] = set()

    def _consider(pa: float, pb: float, pbundle: float) -> None:
        nonlocal best_profit, best_revenue, best_prices, best_assignments
        if pa < -1e-9 or pb < -1e-9 or pbundle < -1e-9:
            return
        pa = max(0.0, pa)
        pb = max(0.0, pb)
        pbundle = max(0.0, pbundle)
        is_bundle_unoffered = pbundle >= price_out - 1e-9
        if not is_bundle_unoffered and pbundle > pa + pb + 1e-9:
            return
        key = (round(pa, 9), round(pb, 9), round(pbundle, 9))
        if key in evaluated:
            return
        evaluated.add(key)
        rev, prof, assigns = _evaluate_mixed_menu(segments, vc_a, vc_b, pa, pb, pbundle)
        if prof > best_profit + 1e-9 or (
            abs(prof - best_profit) <= 1e-9 and rev > best_revenue + 1e-9
        ):
            best_profit = prof
            best_revenue = rev
            best_prices = (pa, pb, pbundle)
            best_assignments = assigns

    def _bundle_breakpoints(pa: float, pb: float) -> list[float]:
        pts: set[float] = {price_out}
        both_limit = pa + pb
        if pa < price_out - 1e-9 and pb < price_out - 1e-9:
            pts.add(both_limit)
        for seg in segments:
            best_non_bundle = max(0.0, seg.wtp_a - pa, seg.wtp_b - pb)
            threshold = (seg.wtp_a + seg.wtp_b) - best_non_bundle
            if 0.0 <= threshold <= both_limit + 1e-9:
                pts.add(min(threshold, both_limit))
        return sorted(pts)

    base_pa = sorted({0.0} | {seg.wtp_a for seg in segments} | {price_out})
    base_pb = sorted({0.0} | {seg.wtp_b for seg in segments} | {price_out})
    finite_base_pa = [pa for pa in base_pa if pa < price_out - 1e-9]
    finite_base_pb = [pb for pb in base_pb if pb < price_out - 1e-9]

    # Family 1: IR-tight (p_a, p_b) with exact IC/IR/no-arbitrage bundle breakpoints.
    for pa in base_pa:
        for pb in base_pb:
            for pbundle in _bundle_breakpoints(pa, pb):
                _consider(pa, pb, pbundle)

    # Family 2: IR-tight p_bundle with IC-tight p_a and p_b.
    base_pbundle = sorted({0.0} | {seg.wtp_a + seg.wtp_b for seg in segments})
    for pbundle in base_pbundle:
        cand_pa = sorted(
            set(base_pa)
            | {pbundle - seg.wtp_b for seg in segments if pbundle - seg.wtp_b >= 0.0}
        )
        cand_pb = sorted(
            set(base_pb)
            | {pbundle - seg.wtp_a for seg in segments if pbundle - seg.wtp_a >= 0.0}
        )
        for pa in cand_pa:
            for pb in cand_pb:
                _consider(pa, pb, pbundle)

    # Family 3: Component-vs-component IC-tight pairs (covers 0-a-b-ab, 0-b-a-ab, stars at a/b).
    for pa in finite_base_pa:
        ic_pb = sorted(
            {pa + seg.wtp_b - seg.wtp_a for seg in segments if pa + seg.wtp_b - seg.wtp_a >= 0.0}
        )
        for pb in ic_pb:
            for pbundle in _bundle_breakpoints(pa, pb):
                _consider(pa, pb, pbundle)

    for pb in finite_base_pb:
        ic_pa = sorted(
            {pb + seg.wtp_a - seg.wtp_b for seg in segments if pb + seg.wtp_a - seg.wtp_b >= 0.0}
        )
        for pa in ic_pa:
            for pbundle in _bundle_breakpoints(pa, pb):
                _consider(pa, pb, pbundle)

    # Family 4: Remaining four length-3 IC spanning-tree chain topologies.
    # 4a: 0 - a - ab - b
    for pa in finite_base_pa:
        for seg_j in segments:
            pab = pa + seg_j.wtp_b
            for seg_k in segments:
                pb = pab - seg_k.wtp_a
                if pb >= 0.0 and pab <= pa + pb + 1e-9:
                    _consider(pa, pb, pab)

    # 4b: 0 - b - ab - a
    for pb in finite_base_pb:
        for seg_j in segments:
            pab = pb + seg_j.wtp_a
            for seg_k in segments:
                pa = pab - seg_k.wtp_b
                if pa >= 0.0 and pab <= pa + pb + 1e-9:
                    _consider(pa, pb, pab)

    # 4c: 0 - ab - a - b
    for pab in base_pbundle:
        for seg_j in segments:
            pa = pab - seg_j.wtp_b
            if pa < 0.0:
                continue
            for seg_k in segments:
                pb = pa + seg_k.wtp_b - seg_k.wtp_a
                if pb >= 0.0 and pab <= pa + pb + 1e-9:
                    _consider(pa, pb, pab)

    # 4d: 0 - ab - b - a
    for pab in base_pbundle:
        for seg_j in segments:
            pb = pab - seg_j.wtp_a
            if pb < 0.0:
                continue
            for seg_k in segments:
                pa = pb + seg_k.wtp_a - seg_k.wtp_b
                if pa >= 0.0 and pab <= pa + pb + 1e-9:
                    _consider(pa, pb, pab)

    pa_opt, pb_opt, pbundle_opt = best_prices
    return RegimeOutcome(
        regime="Mixed Bundling",
        price_a=None if pa_opt >= price_out - 1e-9 else pa_opt,
        price_b=None if pb_opt >= price_out - 1e-9 else pb_opt,
        price_bundle=None if pbundle_opt >= price_out - 1e-9 else pbundle_opt,
        total_revenue=best_revenue,
        total_profit=best_profit,
        assignments=best_assignments,
    )


def calculate_bundling_strategies(
    segments: Sequence[CustomerSegment],
    vc_a: float,
    vc_b: float,
) -> BundlingComparisonResult:
    """Compare optimal Pure Components, Pure Bundling, and Mixed Bundling profits."""
    validated_segments = _validate_segments(segments)
    cost_a = _validate_non_negative("vc_a", vc_a)
    cost_b = _validate_non_negative("vc_b", vc_b)

    max_bundle_wtp = max(seg.wtp_a + seg.wtp_b for seg in validated_segments)
    price_out = max_bundle_wtp + 100.0

    pure_comp = _optimize_pure_components(validated_segments, cost_a, cost_b, price_out)
    pure_bund = _optimize_pure_bundling(validated_segments, cost_a, cost_b, price_out)
    mixed = _optimize_mixed_bundling(validated_segments, cost_a, cost_b, price_out)

    ranked = sorted(
        (pure_comp, pure_bund, mixed),
        key=lambda outcome: outcome.total_profit,
        reverse=True,
    )
    best_regime = ranked[0].regime

    return BundlingComparisonResult(
        segments=validated_segments,
        vc_a=cost_a,
        vc_b=cost_b,
        pure_components=pure_comp,
        pure_bundling=pure_bund,
        mixed_bundling=mixed,
        best_regime=best_regime,
    )


def parse_segments_cli(raw: str) -> list[CustomerSegment]:
    """Parse semicolon-delimited 'name:size:wtp_a:wtp_b' segment specifications."""
    entries = [entry.strip() for entry in raw.split(";") if entry.strip()]
    parsed: list[CustomerSegment] = []
    for entry in entries:
        fields = [field.strip() for field in entry.split(":")]
        if len(fields) != 4:
            raise ValueError(
                f"Invalid segment specification {entry!r}; expected 'name:size:wtp_a:wtp_b'."
            )
        parsed.append(
            CustomerSegment(
                name=fields[0],
                size=float(fields[1]),
                wtp_a=float(fields[2]),
                wtp_b=float(fields[3]),
            )
        )
    return parsed


def plot_bundling_strategies(
    result: BundlingComparisonResult,
    output_path: str | Path = "Bundling_Strategy_Graph.png",
) -> Path:
    """Plot regime profit/revenue comparison and WTP space decision boundaries."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    fig = plt.figure(figsize=(13.0, 5.0))

    ax1 = fig.add_subplot(1, 2, 1)
    outcomes = [result.pure_components, result.pure_bundling, result.mixed_bundling]
    labels = [o.regime for o in outcomes]
    revs = [o.total_revenue for o in outcomes]
    profs = [o.total_profit for o in outcomes]

    x = np.arange(len(labels))
    width = 0.36
    ax1.bar(x - width / 2, revs, width, color="#aec7e8", label="Total Revenue")
    ax1.bar(x + width / 2, profs, width, color="#1f77b4", label="Total Contribution Profit")
    for idx, prof in enumerate(profs):
        ax1.text(
            x[idx] + width / 2,
            prof,
            f"${prof:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Dollars ($)")
    ax1.set_title("Revenue and Contribution by Bundling Regime")
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2)
    max_x = max(seg.wtp_a for seg in result.segments) * 1.15 + 5.0
    max_y = max(seg.wtp_b for seg in result.segments) * 1.15 + 5.0

    mixed = result.mixed_bundling
    if mixed.price_a is not None:
        ax2.axvline(
            mixed.price_a,
            color="#1f77b4",
            linestyle="--",
            linewidth=1.3,
            label=f"Mixed P_A = ${mixed.price_a:,.2f}",
        )
    if mixed.price_b is not None:
        ax2.axhline(
            mixed.price_b,
            color="#ff7f0e",
            linestyle="--",
            linewidth=1.3,
            label=f"Mixed P_B = ${mixed.price_b:,.2f}",
        )
    if mixed.price_bundle is not None:
        xs = np.linspace(0.0, min(max_x, mixed.price_bundle), 100)
        ys = mixed.price_bundle - xs
        ax2.plot(
            xs,
            ys,
            color="#2ca02c",
            linestyle="-.",
            linewidth=1.5,
            label=f"Mixed P_Bundle = ${mixed.price_bundle:,.2f}",
        )

    choice_colors: dict[PurchaseChoice, str] = {
        "A": "#1f77b4",
        "B": "#ff7f0e",
        "A+B": "#9467bd",
        "Bundle": "#2ca02c",
        "None": "#7f7f7f",
    }
    for seg in result.segments:
        choice = mixed.assignments[seg.name]
        color = choice_colors[choice]
        ax2.scatter([seg.wtp_a], [seg.wtp_b], s=max(70.0, seg.size * 1.2), color=color, zorder=5)
        ax2.annotate(
            f"{seg.name} ({choice})",
            xy=(seg.wtp_a, seg.wtp_b),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=8.5,
        )

    ax2.set_xlim(0.0, max_x)
    ax2.set_ylim(0.0, max_y)
    ax2.set_xlabel("WTP for Product A ($)")
    ax2.set_ylabel("WTP for Product B ($)")
    ax2.set_title("Mixed Bundling Segment Allocation in WTP Space")
    ax2.legend(loc="upper right", fontsize=8.5)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Bundling Strategy Optimization", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _format_price(value: float | None) -> str:
    return "Not Offered" if value is None else f"${value:,.2f}"


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    default_seg_str = ";".join(
        f"{s.name}:{s.size:g}:{s.wtp_a:g}:{s.wtp_b:g}" for s in DEFAULT_SEGMENTS
    )
    parser = argparse.ArgumentParser(
        description="Optimize Pure Components, Pure Bundling, and Mixed Bundling profits."
    )
    parser.add_argument(
        "--segments",
        type=str,
        default=default_seg_str,
        help="Semicolon-separated segments in 'name:size:wtp_a:wtp_b' format (min 3)",
    )
    parser.add_argument("--vc_a", type=float, default=20.0, help="Unit variable cost of A ($)")
    parser.add_argument("--vc_b", type=float, default=30.0, help="Unit variable cost of B ($)")
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Bundling_Strategy_Graph.png"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    segments = parse_segments_cli(args.segments)
    res = calculate_bundling_strategies(segments=segments, vc_a=args.vc_a, vc_b=args.vc_b)

    for outcome in (res.pure_components, res.pure_bundling, res.mixed_bundling):
        print(f"{outcome.regime} Price A: {_format_price(outcome.price_a)}")
        print(f"{outcome.regime} Price B: {_format_price(outcome.price_b)}")
        print(f"{outcome.regime} Bundle Price: {_format_price(outcome.price_bundle)}")
        print(f"{outcome.regime} Revenue: ${outcome.total_revenue:,.2f}")
        print(f"{outcome.regime} Profit: ${outcome.total_profit:,.2f}")
        assign_summary = ", ".join(f"{k}={v}" for k, v in outcome.assignments.items())
        print(f"{outcome.regime} Assignments: {assign_summary}")
    print(f"Best Bundling Regime: {res.best_regime}")

    if not args.no_plot:
        out_path = plot_bundling_strategies(res)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
