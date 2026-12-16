"""Van Westendorp Price Sensitivity Meter (PSM) calculator.

Linearly interpolates the four Van Westendorp price thresholds:
Point of Marginal Cheapness (PMC), Optimal Price Point (OPP),
Indifference Price Point (IDP), Point of Marginal Expensiveness (PME),
and the Acceptable Price Range [PMC, PME]. Standalone and Pyodide-ready.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

PSMConvention = Literal["direct", "reversed"]

DEFAULT_PRICES: tuple[float, ...] = (10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0)
DEFAULT_TOO_CHEAP: tuple[float, ...] = (96.0, 82.0, 58.0, 32.0, 14.0, 5.0, 1.0, 0.0, 0.0, 0.0)
DEFAULT_BARGAIN: tuple[float, ...] = (100.0, 96.0, 85.0, 65.0, 42.0, 22.0, 10.0, 4.0, 1.0, 0.0)
DEFAULT_EXPENSIVE: tuple[float, ...] = (0.0, 2.0, 8.0, 20.0, 38.0, 60.0, 78.0, 90.0, 96.0, 100.0)
DEFAULT_TOO_EXPENSIVE: tuple[float, ...] = (0.0, 0.0, 1.0, 4.0, 12.0, 28.0, 50.0, 72.0, 88.0, 97.0)


@dataclass(frozen=True)
class PSMIntersection:
    """Interpolated intersection price and cumulative respondent share (%)."""

    price: float
    share_pct: float


@dataclass(frozen=True)
class VanWestendorpResult:
    """Complete Van Westendorp Price Sensitivity Meter output."""

    convention: PSMConvention
    prices: tuple[float, ...]
    too_cheap: tuple[float, ...]
    bargain: tuple[float, ...]
    expensive: tuple[float, ...]
    too_expensive: tuple[float, ...]
    pmc: PSMIntersection
    opp: PSMIntersection
    idp: PSMIntersection
    pme: PSMIntersection
    acceptable_range_width: float


def _parse_float_csv(raw: str) -> list[float]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("Comma-separated numeric list cannot be empty.")
    return [float(part) for part in parts]


def _validate_series(name: str, values: Sequence[float]) -> tuple[float, ...]:
    if len(values) < 2:
        raise ValueError(f"{name} must contain at least 2 points.")
    cleaned: list[float] = []
    for idx, val in enumerate(values):
        if not math.isfinite(val):
            raise ValueError(f"{name}[{idx}] must be finite, got {val!r}.")
        cleaned.append(float(val))
    return tuple(cleaned)


def _interpolate_crossing(
    prices: Sequence[float],
    decreasing: Sequence[float],
    increasing: Sequence[float],
    label: str,
) -> PSMIntersection:
    """Linearly interpolate the crossing of a non-increasing and non-decreasing curve."""
    diffs = [d - inc for d, inc in zip(decreasing, increasing, strict=True)]
    for idx, diff in enumerate(diffs):
        if math.isclose(diff, 0.0, abs_tol=1e-12):
            return PSMIntersection(price=prices[idx], share_pct=decreasing[idx])

    for idx in range(len(diffs) - 1):
        d0 = diffs[idx]
        d1 = diffs[idx + 1]
        if (d0 > 0.0 and d1 < 0.0) or (d0 < 0.0 and d1 > 0.0):
            t = d0 / (d0 - d1)
            cross_price = prices[idx] + t * (prices[idx + 1] - prices[idx])
            cross_share = decreasing[idx] + t * (decreasing[idx + 1] - decreasing[idx])
            return PSMIntersection(price=cross_price, share_pct=cross_share)

    raise ValueError(f"Curves do not intersect within the supplied price grid for {label}.")


def calculate_van_westendorp(
    prices: Sequence[float],
    too_cheap: Sequence[float],
    bargain: Sequence[float],
    expensive: Sequence[float],
    too_expensive: Sequence[float],
    convention: PSMConvention = "direct",
) -> VanWestendorpResult:
    """Compute PMC, OPP, IDP, PME, and acceptable price range via linear interpolation.

    Args:
        prices: Strictly increasing non-negative price grid.
        too_cheap: Non-increasing cumulative % saying price is too cheap [0, 100].
        bargain: Non-increasing cumulative % saying price is a bargain/good value [0, 100].
        expensive: Non-decreasing cumulative % saying price is expensive [0, 100].
        too_expensive: Non-decreasing cumulative % saying price is too expensive [0, 100].
        convention: ``"direct"`` intersects the 4 raw curves directly (PMC = Too Cheap vs
            Expensive; PME = Bargain vs Too Expensive). ``"reversed"`` uses the original
            1976 reversed curves (PMC = Too Cheap vs Not Bargain; PME = Not Expensive vs
            Too Expensive).
    """
    if convention not in ("direct", "reversed"):
        raise ValueError(f"convention must be 'direct' or 'reversed', got {convention!r}.")

    p_t = _validate_series("prices", prices)
    tc_t = _validate_series("too_cheap", too_cheap)
    b_t = _validate_series("bargain", bargain)
    e_t = _validate_series("expensive", expensive)
    te_t = _validate_series("too_expensive", too_expensive)

    n = len(p_t)
    if not (len(tc_t) == len(b_t) == len(e_t) == len(te_t) == n):
        raise ValueError("All price and cumulative share series must have identical length.")

    if p_t[0] < 0.0:
        raise ValueError("prices must be non-negative.")
    for idx in range(n - 1):
        if p_t[idx + 1] <= p_t[idx]:
            raise ValueError("prices must be strictly increasing.")

    for series_name, series in (
        ("too_cheap", tc_t),
        ("bargain", b_t),
        ("expensive", e_t),
        ("too_expensive", te_t),
    ):
        for val in series:
            if val < 0.0 or val > 100.0:
                raise ValueError(f"{series_name} shares must lie in [0, 100], got {val}.")

    for idx in range(n - 1):
        if tc_t[idx + 1] > tc_t[idx] + 1e-9:
            raise ValueError("too_cheap cumulative shares must be monotonically non-increasing.")
        if b_t[idx + 1] > b_t[idx] + 1e-9:
            raise ValueError("bargain cumulative shares must be monotonically non-increasing.")
        if e_t[idx + 1] < e_t[idx] - 1e-9:
            raise ValueError("expensive cumulative shares must be monotonically non-decreasing.")
        if te_t[idx + 1] < te_t[idx] - 1e-9:
            raise ValueError(
                "too_expensive cumulative shares must be monotonically non-decreasing."
            )

    for idx in range(n):
        if tc_t[idx] > b_t[idx] + 1e-9:
            raise ValueError(
                f"too_cheap ({tc_t[idx]}) cannot exceed bargain ({b_t[idx]}) at index {idx}."
            )
        if te_t[idx] > e_t[idx] + 1e-9:
            raise ValueError(
                f"too_expensive ({te_t[idx]}) cannot exceed expensive ({e_t[idx]}) at index {idx}."
            )
        if b_t[idx] + e_t[idx] > 100.0 + 1e-9:
            raise ValueError(
                f"bargain ({b_t[idx]}) + expensive ({e_t[idx]}) cannot exceed 100% at index {idx}."
            )

    opp = _interpolate_crossing(p_t, tc_t, te_t, "OPP")

    if convention == "direct":
        idp = _interpolate_crossing(p_t, b_t, e_t, "IDP")
        pmc = _interpolate_crossing(p_t, tc_t, e_t, "PMC")
        pme = _interpolate_crossing(p_t, b_t, te_t, "PME")
    else:
        not_bargain = tuple(100.0 - val for val in b_t)
        not_expensive = tuple(100.0 - val for val in e_t)
        idp = _interpolate_crossing(p_t, not_expensive, not_bargain, "IDP")
        pmc = _interpolate_crossing(p_t, tc_t, not_bargain, "PMC")
        pme = _interpolate_crossing(p_t, not_expensive, te_t, "PME")

    if pme.price < pmc.price - 1e-9:
        raise ValueError(
            f"Inverted acceptable price range: PME ({pme.price:.4f}) < PMC ({pmc.price:.4f})."
        )

    return VanWestendorpResult(
        convention=convention,
        prices=p_t,
        too_cheap=tc_t,
        bargain=b_t,
        expensive=e_t,
        too_expensive=te_t,
        pmc=pmc,
        opp=opp,
        idp=idp,
        pme=pme,
        acceptable_range_width=max(0.0, pme.price - pmc.price),
    )


def plot_van_westendorp(
    result: VanWestendorpResult,
    output_path: str | Path = "Van_Westendorp_PSM_Graph.png",
) -> Path:
    """Plot the four Van Westendorp cumulative curves and threshold intersections."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    p = np.asarray(result.prices, dtype=float)

    fig = plt.figure(figsize=(9.2, 5.4))
    ax = fig.add_subplot(1, 1, 1)

    ax.axvspan(
        result.pmc.price,
        result.pme.price,
        color="#d9ead3",
        alpha=0.55,
        label=f"Acceptable Range [${result.pmc.price:,.2f}, ${result.pme.price:,.2f}]",
    )

    ax.plot(p, result.too_cheap, color="#1f77b4", linewidth=2.0, label="Too Cheap")
    if result.convention == "direct":
        ax.plot(p, result.bargain, color="#2ca02c", linewidth=2.0, label="Bargain / Good Value")
        ax.plot(p, result.expensive, color="#ff7f0e", linewidth=2.0, label="Expensive")
    else:
        not_bargain = [100.0 - v for v in result.bargain]
        not_expensive = [100.0 - v for v in result.expensive]
        ax.plot(p, not_bargain, color="#2ca02c", linewidth=2.0, label="Not a Bargain (100 - B)")
        ax.plot(p, not_expensive, color="#ff7f0e", linewidth=2.0, label="Not Expensive (100 - E)")
    ax.plot(p, result.too_expensive, color="#d62728", linewidth=2.0, label="Too Expensive")

    markers = [
        ("PMC", result.pmc, "#1f77b4", (-35, 16)),
        ("OPP", result.opp, "#9467bd", (-38, -24)),
        ("IDP", result.idp, "#8c564b", (12, 14)),
        ("PME", result.pme, "#d62728", (12, -20)),
    ]
    for label, point, color, offset in markers:
        ax.scatter([point.price], [point.share_pct], color=color, s=55, zorder=6)
        ax.annotate(
            f"{label}: ${point.price:,.2f}",
            xy=(point.price, point.share_pct),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": color, "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.9},
        )

    ax.set_title(
        f"Van Westendorp Price Sensitivity Meter ({result.convention.title()} Curves)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Price ($)")
    ax.set_ylabel("Cumulative Respondent Share (%)")
    ax.set_ylim(-2.0, 104.0)
    ax.legend(loc="center right", fontsize=8.5)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Calculate Van Westendorp PSM thresholds (PMC, OPP, IDP, PME)."
    )
    parser.add_argument(
        "--prices",
        type=str,
        default=",".join(str(x) for x in DEFAULT_PRICES),
        help="Comma-separated strictly increasing price points",
    )
    parser.add_argument(
        "--too_cheap",
        type=str,
        default=",".join(str(x) for x in DEFAULT_TOO_CHEAP),
        help="Comma-separated Too Cheap cumulative shares (%%)",
    )
    parser.add_argument(
        "--bargain",
        type=str,
        default=",".join(str(x) for x in DEFAULT_BARGAIN),
        help="Comma-separated Bargain/Good Value cumulative shares (%%)",
    )
    parser.add_argument(
        "--expensive",
        type=str,
        default=",".join(str(x) for x in DEFAULT_EXPENSIVE),
        help="Comma-separated Expensive cumulative shares (%%)",
    )
    parser.add_argument(
        "--too_expensive",
        type=str,
        default=",".join(str(x) for x in DEFAULT_TOO_EXPENSIVE),
        help="Comma-separated Too Expensive cumulative shares (%%)",
    )
    parser.add_argument(
        "--convention",
        choices=("direct", "reversed"),
        default="direct",
        help="Intersection convention: direct 4 curves or 1976 reversed middle curves",
    )
    parser.add_argument(
        "--no_plot", action="store_true", help="Skip generating Van_Westendorp_PSM_Graph.png"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CLI workflow."""
    args = build_parser().parse_args(argv)
    res = calculate_van_westendorp(
        prices=_parse_float_csv(args.prices),
        too_cheap=_parse_float_csv(args.too_cheap),
        bargain=_parse_float_csv(args.bargain),
        expensive=_parse_float_csv(args.expensive),
        too_expensive=_parse_float_csv(args.too_expensive),
        convention=args.convention,
    )

    print(f"Curve Convention: {res.convention}")
    print(f"Point of Marginal Cheapness (PMC): ${res.pmc.price:,.2f}")
    print(f"Optimal Price Point (OPP): ${res.opp.price:,.2f}")
    print(f"Indifference Price Point (IDP): ${res.idp.price:,.2f}")
    print(f"Point of Marginal Expensiveness (PME): ${res.pme.price:,.2f}")
    print(f"Acceptable Price Range: ${res.pmc.price:,.2f} to ${res.pme.price:,.2f}")
    print(f"Acceptable Range Width: ${res.acceptable_range_width:,.2f}")

    if not args.no_plot:
        out_path = plot_van_westendorp(res)
        print(f"Chart Saved: {out_path}")

    return 0


if __name__ == "__main__":
    if (exit_code := main()) != 0:
        raise SystemExit(exit_code)
