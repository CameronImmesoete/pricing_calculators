"""Unit, analytical, property, CLI, and headless chart tests for all 10 calculators."""

from __future__ import annotations

import math
import random
import runpy
import subprocess
import sys
from pathlib import Path
from statistics import NormalDist

import pytest

import bundling_strategy_calculator as bundling
import competitive_bidding_hhi_calculator as bidding
import freemium_tier_economics_calculator as freemium
import optimal_price_demand_calculator as opt_demand
import portfolio_cross_price_calculator as portfolio
import promotion_breakeven_calculator as promo
import skimming_vs_penetration_npv_calculator as skim_pen
import two_part_tariff_calculator as two_part
import van_westendorp_psm_calculator as vw_psm
import yield_management_capacity_calculator as yield_mgmt

REPO_ROOT = Path(__file__).resolve().parent.parent
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

ALL_CALCULATOR_GRAPHS: tuple[tuple[str, str], ...] = (
    ("optimal_price_demand_calculator.py", "Optimal_Price_Demand_Graph.png"),
    ("portfolio_cross_price_calculator.py", "Portfolio_Cross_Price_Graph.png"),
    ("promotion_breakeven_calculator.py", "Promotion_Breakeven_Graph.png"),
    ("van_westendorp_psm_calculator.py", "Van_Westendorp_PSM_Graph.png"),
    ("bundling_strategy_calculator.py", "Bundling_Strategy_Graph.png"),
    ("two_part_tariff_calculator.py", "Two_Part_Tariff_Graph.png"),
    ("yield_management_capacity_calculator.py", "Yield_Management_Graph.png"),
    ("freemium_tier_economics_calculator.py", "Freemium_Tier_Economics_Graph.png"),
    ("skimming_vs_penetration_npv_calculator.py", "Skimming_vs_Penetration_NPV_Graph.png"),
    ("competitive_bidding_hhi_calculator.py", "Competitive_Bidding_Graph.png"),
)


# ---------------------------------------------------------------------------
# 1. optimal_price_demand_calculator
# ---------------------------------------------------------------------------


def test_optimal_price_demand_closed_form_and_lerner_identities() -> None:
    lin = opt_demand.calculate_linear_optimal_price(1000.0, 10.0, 20.0)
    assert lin.max_wtp == pytest.approx(100.0)
    assert lin.optimal_price == pytest.approx(60.0)
    assert lin.optimal_quantity == pytest.approx(400.0)
    assert lin.max_profit == pytest.approx(16000.0)
    assert lin.lerner_index_at_opt == pytest.approx(-1.0 / lin.point_elasticity_at_opt)

    iso = opt_demand.calculate_isoelastic_optimal_price(500000.0, -2.5, 20.0)
    assert iso.optimal_price == pytest.approx(20.0 / (1.0 - 0.4))
    assert iso.lerner_index_at_opt == pytest.approx(-1.0 / iso.elasticity)

    semi = opt_demand.calculate_semilog_optimal_price(8.0, 0.05, 20.0)
    assert semi.optimal_price == pytest.approx(40.0)
    assert semi.optimal_quantity == pytest.approx(math.exp(8.0 - 0.05 * 40.0))
    assert semi.lerner_index_at_opt == pytest.approx(-1.0 / semi.point_elasticity_at_opt)

    # Semi-log 100% cost pass-through property.
    semi_higher_vc = opt_demand.calculate_semilog_optimal_price(8.0, 0.05, 27.5)
    assert semi_higher_vc.optimal_price - semi.optimal_price == pytest.approx(7.5)

    arc_ab = opt_demand.calculate_arc_elasticity(50.0, 500.0, 60.0, 400.0)
    arc_ba = opt_demand.calculate_arc_elasticity(60.0, 400.0, 50.0, 500.0)
    assert arc_ab == pytest.approx((-100.0 / 10.0) * (110.0 / 900.0))
    assert arc_ab == pytest.approx(arc_ba)

    diag_lower = opt_demand.calculate_lerner_diagnostic(50.0, 20.0, -2.0)
    assert diag_lower.recommendation == "Lower Price"
    assert diag_lower.implied_isoelastic_price == pytest.approx(40.0)

    diag_opt = opt_demand.calculate_lerner_diagnostic(40.0, 20.0, -2.0)
    assert diag_opt.recommendation == "Optimal"

    diag_raise = opt_demand.calculate_lerner_diagnostic(30.0, 20.0, -0.5)
    assert diag_raise.recommendation == "Raise Price"
    assert diag_raise.implied_isoelastic_price is None


def test_optimal_price_demand_validation_errors() -> None:
    with pytest.raises(ValueError):
        opt_demand.calculate_linear_optimal_price(1000.0, 10.0, 100.0)
    with pytest.raises(ValueError):
        opt_demand.calculate_linear_optimal_price(float("nan"), 10.0, 20.0)
    with pytest.raises(ValueError):
        opt_demand.calculate_linear_optimal_price(1000.0, -5.0, 20.0)
    with pytest.raises(ValueError):
        opt_demand.calculate_isoelastic_optimal_price(1000.0, -1.0, 10.0)
    with pytest.raises(ValueError):
        opt_demand.calculate_isoelastic_optimal_price(1000.0, -2.0, 0.0)
    with pytest.raises(ValueError):
        opt_demand.calculate_semilog_optimal_price(1000.0, 0.05, 1.0)
    with pytest.raises(ValueError):
        opt_demand.calculate_arc_elasticity(50.0, 100.0, 50.0, 90.0)
    with pytest.raises(ValueError):
        opt_demand.calculate_lerner_diagnostic(50.0, 20.0, 1.5)
    with pytest.raises(ValueError):
        opt_demand.calculate_linear_optimal_price(1000.0, 10.0, float("inf"))
    # Overflowing optimal_price**eps raises ValueError (not OverflowError).
    with pytest.raises(ValueError):
        opt_demand.calculate_isoelastic_optimal_price(1000.0, -500.0, 0.1)
    with pytest.raises(ValueError):
        opt_demand.calculate_isoelastic_optimal_price(1e305, -2.0, 0.001)


def test_optimal_price_demand_steep_elasticity_plot(tmp_path: Path) -> None:
    """Verify eps < -51 keeps P* inside plotted isoelastic x-range without clipping."""
    lin = opt_demand.calculate_linear_optimal_price(1000.0, 10.0, 20.0)
    iso = opt_demand.calculate_isoelastic_optimal_price(1e80, -60.0, 20.0)
    semi = opt_demand.calculate_semilog_optimal_price(8.0, 0.05, 20.0)
    assert iso.optimal_price > iso.unit_vc
    assert max(iso.unit_vc, iso.optimal_price * 0.55) < iso.optimal_price
    out = opt_demand.plot_optimal_price_demand(lin, iso, semi, tmp_path / "steep_iso.png")
    assert out.is_file()
    assert out.read_bytes().startswith(PNG_SIGNATURE)


# ---------------------------------------------------------------------------
# 2. portfolio_cross_price_calculator
# ---------------------------------------------------------------------------


def test_portfolio_cross_price_complement_and_substitute() -> None:
    comp = portfolio.calculate_portfolio_pricing(
        demand_intercept=1000.0,
        demand_slope=5.0,
        focal_vc=60.0,
        cross_rate=2.0,
        related_margin=25.0,
        relationship="complement",
    )
    assert comp.standalone_price == pytest.approx(130.0)
    assert comp.effective_vc == pytest.approx(10.0)
    assert comp.portfolio_price == pytest.approx(105.0)
    assert comp.portfolio_quantity == pytest.approx(475.0)
    assert comp.portfolio_total_profit == pytest.approx(45125.0)
    assert comp.portfolio_profit_gain == pytest.approx(3125.0)
    assert not comp.price_floored_at_zero

    # Extreme complement floors focal price at $0 (loss leader).
    loss_leader = portfolio.calculate_portfolio_pricing(
        demand_intercept=100.0,
        demand_slope=1.0,
        focal_vc=20.0,
        cross_rate=5.0,
        related_margin=30.0,
        relationship="complement",
    )
    assert loss_leader.portfolio_price == pytest.approx(0.0)
    assert loss_leader.price_floored_at_zero

    # Substitute raises optimal focal price above standalone.
    sub = portfolio.calculate_portfolio_pricing(
        demand_intercept=1000.0,
        demand_slope=5.0,
        focal_vc=60.0,
        cross_rate=0.5,
        related_margin=40.0,
        relationship="substitute",
    )
    assert sub.effective_vc == pytest.approx(80.0)
    assert sub.portfolio_price == pytest.approx(140.0)
    assert sub.portfolio_price > sub.standalone_price
    assert sub.portfolio_profit_gain > 0.0

    # Substitute choke-out when effective_vc >= max_wtp.
    choked = portfolio.calculate_portfolio_pricing(
        demand_intercept=100.0,
        demand_slope=1.0,
        focal_vc=60.0,
        cross_rate=1.0,
        related_margin=50.0,
        relationship="substitute",
    )
    assert choked.portfolio_quantity == pytest.approx(0.0)
    assert choked.portfolio_total_profit == pytest.approx(0.0)


def test_portfolio_cross_price_validation_errors() -> None:
    with pytest.raises(ValueError):
        portfolio.calculate_portfolio_pricing(
            100.0, 1.0, 10.0, 1.0, 10.0, relationship="invalid"  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        portfolio.calculate_portfolio_pricing(100.0, 1.0, 100.0, 1.0, 10.0)
    with pytest.raises(ValueError):
        portfolio.calculate_portfolio_pricing(100.0, 1.0, 10.0, -0.5, 10.0)
    with pytest.raises(ValueError):
        portfolio.calculate_portfolio_pricing(float("nan"), 1.0, 10.0, 1.0, 10.0)


# ---------------------------------------------------------------------------
# 3. promotion_breakeven_calculator
# ---------------------------------------------------------------------------


def test_promotion_breakeven_exact_and_indifference_identities() -> None:
    res = promo.calculate_promotion_breakeven(
        baseline_price=100.0,
        baseline_vc=60.0,
        price_cut=-10.0,
        vc_change=-3.0,
        attach_rate=0.5,
        complement_margin=30.0,
        price_increase=10.0,
        sub_rate=0.4,
        sub_margin=35.0,
    )
    assert res.baseline_ucm == pytest.approx(40.0)
    assert res.standard_cut_breakeven_pct == pytest.approx(100.0 * 10.0 / 30.0)
    assert res.vc_adjusted_cut_breakeven_pct == pytest.approx(100.0 * 7.0 / 33.0)
    assert res.complement_cut_breakeven_pct == pytest.approx(100.0 * 10.0 / 45.0)
    assert res.standard_increase_max_loss_pct == pytest.approx(-100.0 * 10.0 / 50.0)
    assert res.substitute_increase_max_loss_pct == pytest.approx(-100.0 * 10.0 / 36.0)

    # Verify exact contribution indifference identity for standard price cut.
    assert res.standard_cut_breakeven_pct is not None
    new_vol_factor = 1.0 + res.standard_cut_breakeven_pct / 100.0
    assert (res.baseline_ucm + res.price_cut) * new_vol_factor == pytest.approx(res.baseline_ucm)

    # Loss-leader focal price below focal VC remains feasible with complement margin.
    loss_leader_be = promo.calculate_breakeven_volume_change(
        unit_contribution_margin=10.0,
        price_change=-15.0,
        cross_margin_effect=20.0,
    )
    assert loss_leader_be == pytest.approx(15.0 / 15.0)


def test_promotion_breakeven_loss_leader_substitution_cap_and_plot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify infeasible cuts return None, high substitution caps at -100%, and plots scale."""
    loss_leader = promo.calculate_promotion_breakeven(
        baseline_price=100.0,
        baseline_vc=90.0,
        price_cut=-15.0,
        vc_change=-8.0,
        attach_rate=1.0,
        complement_margin=20.0,
        price_increase=10.0,
        sub_rate=0.9,
        sub_margin=60.0,
    )
    assert loss_leader.standard_cut_breakeven_pct is None
    assert loss_leader.vc_adjusted_cut_breakeven_pct == pytest.approx(100.0 * 7.0 / 3.0)
    assert loss_leader.complement_cut_breakeven_pct == pytest.approx(100.0)
    assert loss_leader.substitute_increase_max_loss_pct == pytest.approx(-100.0)

    # Exact equality boundary sub_rate * sub_margin == baseline_ucm also yields -100.0%.
    boundary_sub = promo.calculate_promotion_breakeven(
        baseline_price=100.0,
        baseline_vc=60.0,
        price_cut=-35.0,
        price_increase=10.0,
        sub_rate=0.8,
        sub_margin=50.0,
    )
    assert boundary_sub.standard_cut_breakeven_pct == pytest.approx(700.0)
    assert boundary_sub.substitute_increase_max_loss_pct == pytest.approx(-100.0)

    # Both loss-leader and steep feasible cut (> 72% of UCM) render cleanly.
    p1 = promo.plot_promotion_breakeven(loss_leader, tmp_path / "loss_leader.png")
    p2 = promo.plot_promotion_breakeven(boundary_sub, tmp_path / "steep_cut.png")
    assert p1.read_bytes().startswith(PNG_SIGNATURE)
    assert p2.read_bytes().startswith(PNG_SIGNATURE)

    # CLI output displays infeasible label without crashing.
    rc = promo.main(
        [
            "--baseline_price=100",
            "--baseline_vc=90",
            "--price_cut=-15",
            "--vc_change=-8",
            "--attach_rate=1.0",
            "--complement_margin=20",
            "--sub_rate=0.9",
            "--sub_margin=60",
            "--no_plot",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    assert "Infeasible (negative unit contribution)" in captured
    assert "-100.00%" in captured


def test_promotion_breakeven_validation_errors() -> None:
    with pytest.raises(ValueError):
        promo.calculate_breakeven_volume_change(20.0, -20.0)
    with pytest.raises(ValueError):
        promo.calculate_promotion_breakeven(100.0, 100.0, -10.0)
    with pytest.raises(ValueError):
        promo.calculate_promotion_breakeven(100.0, 60.0, 5.0)
    with pytest.raises(ValueError):
        promo.calculate_promotion_breakeven(100.0, 60.0, -110.0)
    with pytest.raises(ValueError):
        promo.calculate_promotion_breakeven(100.0, 10.0, -5.0, vc_change=-15.0)
    with pytest.raises(ValueError):
        promo.calculate_promotion_breakeven(100.0, 60.0, -10.0, sub_rate=1.5)
    with pytest.raises(ValueError):
        promo.calculate_promotion_breakeven(float("inf"), 60.0, -10.0)


# ---------------------------------------------------------------------------
# 4. van_westendorp_psm_calculator
# ---------------------------------------------------------------------------


def test_van_westendorp_exact_interpolation_and_conventions() -> None:
    direct = vw_psm.calculate_van_westendorp(
        prices=vw_psm.DEFAULT_PRICES,
        too_cheap=vw_psm.DEFAULT_TOO_CHEAP,
        bargain=vw_psm.DEFAULT_BARGAIN,
        expensive=vw_psm.DEFAULT_EXPENSIVE,
        too_expensive=vw_psm.DEFAULT_TOO_EXPENSIVE,
        convention="direct",
    )
    assert direct.pmc.price == pytest.approx(40.0 + 10.0 * (12.0 / 36.0))
    assert direct.opp.price == pytest.approx(50.0 + 10.0 * (2.0 / 25.0))
    assert direct.idp.price == pytest.approx(50.0 + 10.0 * (4.0 / 42.0))
    assert direct.pme.price == pytest.approx(50.0 + 10.0 * (30.0 / 36.0))
    assert direct.pmc.price <= min(direct.opp.price, direct.idp.price)
    assert max(direct.opp.price, direct.idp.price) <= direct.pme.price

    rev = vw_psm.calculate_van_westendorp(
        prices=vw_psm.DEFAULT_PRICES,
        too_cheap=vw_psm.DEFAULT_TOO_CHEAP,
        bargain=vw_psm.DEFAULT_BARGAIN,
        expensive=vw_psm.DEFAULT_EXPENSIVE,
        too_expensive=vw_psm.DEFAULT_TOO_EXPENSIVE,
        convention="reversed",
    )
    assert rev.opp.price == pytest.approx(direct.opp.price)
    assert rev.idp.price == pytest.approx(direct.idp.price)
    assert rev.idp.share_pct == pytest.approx(100.0 - direct.idp.share_pct)
    assert rev.idp.share_pct == pytest.approx(59.904761904761905)
    assert rev.pmc.price <= min(rev.opp.price, rev.idp.price)
    assert max(rev.opp.price, rev.idp.price) <= rev.pme.price

    # Exact grid-point intersection test.
    exact = vw_psm.calculate_van_westendorp(
        prices=[10.0, 20.0, 30.0],
        too_cheap=[80.0, 40.0, 0.0],
        bargain=[100.0, 50.0, 0.0],
        expensive=[0.0, 50.0, 100.0],
        too_expensive=[0.0, 40.0, 80.0],
    )
    assert exact.opp.price == pytest.approx(20.0)
    assert exact.idp.price == pytest.approx(20.0)


def test_van_westendorp_validation_errors() -> None:
    with pytest.raises(ValueError):
        vw_psm.calculate_van_westendorp([10.0], [50.0], [50.0], [50.0], [50.0])
    with pytest.raises(ValueError):
        vw_psm.calculate_van_westendorp(
            [10.0, 10.0], [90.0, 10.0], [100.0, 20.0], [10.0, 90.0], [0.0, 80.0]
        )
    with pytest.raises(ValueError):
        vw_psm.calculate_van_westendorp(
            [10.0, 20.0], [50.0, 60.0], [90.0, 80.0], [10.0, 90.0], [0.0, 80.0]
        )
    with pytest.raises(ValueError):
        vw_psm.calculate_van_westendorp(
            [10.0, 20.0], [95.0, 10.0], [90.0, 10.0], [10.0, 90.0], [0.0, 80.0]
        )
    with pytest.raises(ValueError):
        vw_psm.calculate_van_westendorp(
            [10.0, 20.0], [90.0, 80.0], [95.0, 85.0], [10.0, 20.0], [0.0, 5.0]
        )
    with pytest.raises(ValueError):
        vw_psm.calculate_van_westendorp(
            [10.0, 20.0],
            [90.0, 10.0],
            [100.0, 20.0],
            [10.0, 90.0],
            [0.0, 80.0],
            convention="bad",  # type: ignore[arg-type]
        )
    # Respondent coherence violation: bargain + expensive > 100%.
    with pytest.raises(ValueError, match="cannot exceed 100%"):
        vw_psm.calculate_van_westendorp(
            [10.0, 20.0, 30.0],
            [80.0, 40.0, 0.0],
            [100.0, 70.0, 10.0],
            [0.0, 50.0, 100.0],
            [0.0, 30.0, 80.0],
        )


# ---------------------------------------------------------------------------
# 5. bundling_strategy_calculator
# ---------------------------------------------------------------------------


def test_bundling_exact_regimes_and_ic_optimality() -> None:
    res = bundling.calculate_bundling_strategies(bundling.DEFAULT_SEGMENTS, vc_a=20.0, vc_b=30.0)
    assert res.pure_components.total_profit == pytest.approx(16000.0)
    assert res.pure_bundling.total_profit == pytest.approx(16500.0)
    assert res.mixed_bundling.total_profit == pytest.approx(21500.0)
    assert res.best_regime == "Mixed Bundling"
    assert res.mixed_bundling.assignments == {
        "Analytics-Focused": "A",
        "Balanced": "Bundle",
        "Automation-Focused": "B",
    }

    # IC-binding mixed bundling case where optimal p_bundle = p_a + wtp_b_other (not sum of WTPs).
    ic_segments = (
        bundling.CustomerSegment("S1", 10.0, 100.0, 0.0),
        bundling.CustomerSegment("S2", 10.0, 100.0, 40.0),
        bundling.CustomerSegment("S3", 10.0, 0.0, 100.0),
    )
    ic_res = bundling.calculate_bundling_strategies(ic_segments, vc_a=0.0, vc_b=0.0)
    assert ic_res.mixed_bundling.total_profit == pytest.approx(3400.0)
    assert ic_res.mixed_bundling.total_profit >= max(
        ic_res.pure_components.total_profit, ic_res.pure_bundling.total_profit
    )

    # Dominance invariant across varied segment configurations.
    configs = [
        (
            bundling.CustomerSegment("A", 50.0, 80.0, 20.0),
            bundling.CustomerSegment("B", 75.0, 50.0, 50.0),
            bundling.CustomerSegment("C", 40.0, 20.0, 85.0),
            bundling.CustomerSegment("D", 30.0, 95.0, 90.0),
        ),
        (
            bundling.CustomerSegment("Low", 100.0, 15.0, 10.0),
            bundling.CustomerSegment("Mid", 100.0, 40.0, 35.0),
            bundling.CustomerSegment("High", 100.0, 80.0, 75.0),
        ),
    ]
    for segs in configs:
        out = bundling.calculate_bundling_strategies(segs, vc_a=12.0, vc_b=18.0)
        assert out.mixed_bundling.total_profit >= out.pure_components.total_profit - 1e-6
        assert out.mixed_bundling.total_profit >= out.pure_bundling.total_profit - 1e-6


def test_bundling_no_arbitrage_ic_chains_and_randomized_invariants() -> None:
    """Verify no-arbitrage enforcement, length-3 IC chain optima, and randomized trials."""
    # Example 1: arbitrage menu (60, 80, 160) must be blocked; optimal profit is $28,000.
    ex1 = (
        bundling.CustomerSegment("S1", 100.0, 60.0, 10.0),
        bundling.CustomerSegment("S2", 100.0, 10.0, 80.0),
        bundling.CustomerSegment("S3", 100.0, 100.0, 100.0),
    )
    res1 = bundling.calculate_bundling_strategies(ex1, vc_a=0.0, vc_b=0.0)
    assert res1.pure_components.total_profit == pytest.approx(28000.0)
    assert res1.mixed_bundling.total_profit == pytest.approx(28000.0)
    assert res1.mixed_bundling.price_a is not None
    assert res1.mixed_bundling.price_b is not None
    assert res1.mixed_bundling.price_bundle is not None
    assert (
        res1.mixed_bundling.price_bundle
        <= res1.mixed_bundling.price_a + res1.mixed_bundling.price_b + 1e-9
    )
    # Direct menu evaluation enforces no-arbitrage via A+B when p_bundle > p_a + p_b.
    _rev, arb_prof, arb_assigns = bundling._evaluate_mixed_menu(
        ex1, vc_a=0.0, vc_b=0.0, price_a=60.0, price_b=80.0, price_bundle=160.0
    )
    assert arb_prof == pytest.approx(28000.0)
    assert arb_assigns["S3"] == "A+B"

    # Example 2: 0-a-ab-b IC chain achieves (100, 150, 160) and profit $31,000.
    ex2 = (
        bundling.CustomerSegment("S1", 100.0, 100.0, 0.0),
        bundling.CustomerSegment("S2", 100.0, 120.0, 60.0),
        bundling.CustomerSegment("S3", 100.0, 10.0, 200.0),
    )
    res2 = bundling.calculate_bundling_strategies(ex2, vc_a=50.0, vc_b=0.0)
    assert res2.mixed_bundling.price_a is not None
    assert res2.mixed_bundling.price_b is not None
    assert res2.mixed_bundling.price_bundle is not None
    assert res2.mixed_bundling.price_a == pytest.approx(100.0)
    assert res2.mixed_bundling.price_b == pytest.approx(150.0)
    assert res2.mixed_bundling.price_bundle == pytest.approx(160.0)
    assert res2.mixed_bundling.total_profit == pytest.approx(31000.0)
    assert res2.mixed_bundling.price_bundle <= (
        res2.mixed_bundling.price_a + res2.mixed_bundling.price_b + 1e-9
    )

    # Symmetric 0-b-ab-a IC chain achieves (150, 100, 160) and profit $31,000.
    ex2_sym = (
        bundling.CustomerSegment("S1", 100.0, 0.0, 100.0),
        bundling.CustomerSegment("S2", 100.0, 60.0, 120.0),
        bundling.CustomerSegment("S3", 100.0, 200.0, 10.0),
    )
    res2_sym = bundling.calculate_bundling_strategies(ex2_sym, vc_a=0.0, vc_b=50.0)
    assert res2_sym.mixed_bundling.price_a == pytest.approx(150.0)
    assert res2_sym.mixed_bundling.price_b == pytest.approx(100.0)
    assert res2_sym.mixed_bundling.price_bundle == pytest.approx(160.0)
    assert res2_sym.mixed_bundling.total_profit == pytest.approx(31000.0)

    # Randomized 3- and 4-segment trials verifying no-arbitrage and dominance invariants.
    rng = random.Random(20261215)
    for n_segs in (3, 4):
        for _ in range(30):
            segs = tuple(
                bundling.CustomerSegment(
                    name=f"Seg{i}",
                    size=float(rng.randint(10, 200)),
                    wtp_a=float(rng.randint(0, 150)),
                    wtp_b=float(rng.randint(0, 150)),
                )
                for i in range(n_segs)
            )
            vc_a = float(rng.randint(0, 60))
            vc_b = float(rng.randint(0, 60))
            out = bundling.calculate_bundling_strategies(segs, vc_a=vc_a, vc_b=vc_b)
            mixed = out.mixed_bundling
            assert mixed.total_profit >= out.pure_components.total_profit - 1e-6
            assert mixed.total_profit >= out.pure_bundling.total_profit - 1e-6
            if (
                mixed.price_a is not None
                and mixed.price_b is not None
                and mixed.price_bundle is not None
            ):
                assert mixed.price_bundle <= mixed.price_a + mixed.price_b + 1e-9
            # Verify no random feasible no-arbitrage menu beats the exact optimizer.
            for _sample in range(25):
                pa_s = float(rng.randint(0, 160))
                pb_s = float(rng.randint(0, 160))
                pab_s = float(rng.randint(0, int(pa_s + pb_s)))
                _r, sample_prof, _a = bundling._evaluate_mixed_menu(
                    segs, vc_a, vc_b, pa_s, pb_s, pab_s
                )
                assert mixed.total_profit >= sample_prof - 1e-6


def test_bundling_validation_and_cli_parser() -> None:
    parsed = bundling.parse_segments_cli("X:10:50:20;Y:20:40:40;Z:15:10:60")
    assert len(parsed) == 3
    with pytest.raises(ValueError):
        bundling.parse_segments_cli("bad_format")
    with pytest.raises(ValueError):
        bundling.calculate_bundling_strategies(bundling.DEFAULT_SEGMENTS[:2], 10.0, 10.0)
    with pytest.raises(ValueError):
        bundling.calculate_bundling_strategies(
            (
                bundling.CustomerSegment("Dup", 10.0, 50.0, 50.0),
                bundling.CustomerSegment("Dup", 10.0, 40.0, 40.0),
                bundling.CustomerSegment("C", 10.0, 30.0, 30.0),
            ),
            10.0,
            10.0,
        )
    with pytest.raises(ValueError):
        bundling.calculate_bundling_strategies(bundling.DEFAULT_SEGMENTS, -5.0, 10.0)


# ---------------------------------------------------------------------------
# 6. two_part_tariff_calculator
# ---------------------------------------------------------------------------


def test_two_part_tariff_homogeneous_and_two_segment() -> None:
    hom = two_part.calculate_homogeneous_two_part_tariff(100.0, 2.0, 10.0, buyer_count=5.0)
    assert hom.uniform_price == pytest.approx(30.0)
    assert hom.uniform_total_profit == pytest.approx(4000.0)
    assert hom.uniform_surplus_capture_pct == pytest.approx(50.0)
    assert hom.two_part_usage_fee == pytest.approx(10.0)
    assert hom.two_part_fixed_fee == pytest.approx(1600.0)
    assert hom.two_part_total_profit == pytest.approx(2.0 * hom.uniform_total_profit)
    assert hom.two_part_surplus_capture_pct == pytest.approx(100.0)

    # Serve Both optimal case.
    both = two_part.calculate_two_segment_two_part_tariff(
        light_count=400.0,
        light_a=60.0,
        light_b=2.0,
        heavy_count=100.0,
        heavy_a=100.0,
        heavy_b=2.0,
        unit_vc=10.0,
    )
    assert both.optimal_strategy == "Serve Both Segments"
    assert both.optimal_usage_fee == pytest.approx(14.0)
    assert both.optimal_fixed_fee == pytest.approx(256.0)
    assert both.optimal_total_profit == pytest.approx(208000.0)
    assert both.two_part_surplus_capture_pct == pytest.approx(65.0)
    assert both.optimal_total_profit > both.uniform_total_profit

    # Heavy Segment Only optimal case.
    heavy_only = two_part.calculate_two_segment_two_part_tariff(
        light_count=1.0,
        light_a=10.0,
        light_b=1.0,
        heavy_count=1.0,
        heavy_a=20.0,
        heavy_b=1.0,
        unit_vc=2.0,
    )
    assert heavy_only.optimal_strategy == "Heavy Segment Only"
    assert heavy_only.optimal_usage_fee == pytest.approx(2.0)
    assert heavy_only.optimal_fixed_fee == pytest.approx(162.0)
    assert heavy_only.optimal_total_profit == pytest.approx(162.0)


def test_two_part_tariff_below_mc_schmalensee_optimum(tmp_path: Path) -> None:
    """Verify two-segment optimizer finds global below-MC usage fee 0 <= p* < vc."""
    hom = two_part.calculate_homogeneous_two_part_tariff(100.0, 2.0, 10.0)
    below_mc = two_part.calculate_two_segment_two_part_tariff(
        light_count=200.0,
        light_a=80.0,
        light_b=4.0,
        heavy_count=100.0,
        heavy_a=40.0,
        heavy_b=1.0,
        unit_vc=10.0,
    )
    assert below_mc.optimal_strategy == "Serve Both Segments"
    assert 0.0 < below_mc.optimal_usage_fee < below_mc.unit_vc
    assert below_mc.optimal_usage_fee == pytest.approx(25.0 / 3.0)
    assert below_mc.optimal_total_profit == pytest.approx(60833.333333333336)
    # Strictly beats setting usage fee at MC (p = 10 gives profit 60,000).
    assert below_mc.optimal_total_profit > 60000.0

    # Corner below-MC optimum at p* = 0.0.
    zero_usage = two_part.calculate_two_segment_two_part_tariff(
        light_count=120.0,
        light_a=100.0,
        light_b=5.0,
        heavy_count=100.0,
        heavy_a=50.0,
        heavy_b=1.0,
        unit_vc=2.0,
    )
    assert zero_usage.optimal_strategy == "Serve Both Segments"
    assert zero_usage.optimal_usage_fee == pytest.approx(0.0)
    assert zero_usage.optimal_total_profit == pytest.approx(186000.0)
    # Strictly beats setting usage fee at MC (p = 2 gives profit 178,200).
    assert zero_usage.optimal_total_profit > 178200.0

    out = two_part.plot_two_part_tariff(hom, below_mc, tmp_path / "below_mc.png")
    assert out.read_bytes().startswith(PNG_SIGNATURE)


def test_two_part_tariff_validation_errors() -> None:
    with pytest.raises(ValueError):
        two_part.calculate_homogeneous_two_part_tariff(100.0, 2.0, 50.0)
    with pytest.raises(ValueError):
        two_part.calculate_homogeneous_two_part_tariff(100.0, 2.0, 10.0, buyer_count=0.0)
    with pytest.raises(ValueError):
        two_part.calculate_two_segment_two_part_tariff(10.0, 20.0, 1.0, 10.0, 40.0, 1.0, 25.0)
    with pytest.raises(ValueError):
        two_part.calculate_homogeneous_two_part_tariff(float("nan"), 2.0, 10.0)


# ---------------------------------------------------------------------------
# 7. yield_management_capacity_calculator
# ---------------------------------------------------------------------------


def test_yield_management_efficiency_and_littlewood_rule() -> None:
    res = yield_mgmt.calculate_yield_management(
        capacity=200.0,
        rack_rate=300.0,
        discount_rate=180.0,
        high_demand_mean=80.0,
        high_demand_std=20.0,
        high_units_sold=65.0,
        low_units_sold=115.0,
    )
    assert res.occupancy_rate_pct == pytest.approx(90.0)
    assert res.average_realized_rate == pytest.approx((65.0 * 300.0 + 115.0 * 180.0) / 180.0)
    assert res.revpar == pytest.approx(201.0)
    assert res.price_efficiency_pct == pytest.approx((res.average_realized_rate / 300.0) * 100.0)
    assert res.revenue_opportunity_efficiency_pct == pytest.approx(67.0)
    assert res.revenue_opportunity_efficiency_pct == pytest.approx(
        (res.occupancy_rate_pct * res.price_efficiency_pct) / 100.0
    )
    assert res.optimal_protection_level + res.discount_booking_limit == pytest.approx(200.0)

    # Exact symmetry: p_low / p_high == 0.5 => critical_z == 0 => y* == mean.
    half = yield_mgmt.calculate_yield_management(200.0, 400.0, 200.0, 90.0, 15.0, 0.0, 0.0)
    assert half.critical_z == pytest.approx(0.0, abs=1e-12)
    assert half.optimal_protection_level == pytest.approx(90.0)
    assert half.average_realized_rate == pytest.approx(0.0)

    # Monotonicity: lower discount fare raises optimal protection level y*.
    steeper = yield_mgmt.calculate_yield_management(200.0, 400.0, 100.0, 90.0, 15.0, 50.0, 50.0)
    assert steeper.optimal_protection_level > half.optimal_protection_level

    # Clamped protection level plots exact actual spill tail probability (not p_low / p_high).
    clamped = yield_mgmt.calculate_yield_management(
        capacity=60.0,
        rack_rate=300.0,
        discount_rate=100.0,
        high_demand_mean=80.0,
        high_demand_std=20.0,
        high_units_sold=40.0,
        low_units_sold=20.0,
    )
    assert clamped.optimal_protection_level == pytest.approx(60.0)
    actual_tail = 1.0 - NormalDist(80.0, 20.0).cdf(60.0)
    assert actual_tail == pytest.approx(0.841344746, rel=1e-5)
    assert not math.isclose(actual_tail, clamped.discount_rate / clamped.rack_rate, abs_tol=0.1)


def test_yield_management_clamped_plot_renders_actual_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clamped = yield_mgmt.calculate_yield_management(
        capacity=60.0,
        rack_rate=300.0,
        discount_rate=100.0,
        high_demand_mean=80.0,
        high_demand_std=20.0,
        high_units_sold=40.0,
        low_units_sold=20.0,
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.axes

    captured_labels: list[str] = []
    orig_fill_between = matplotlib.axes.Axes.fill_between

    def _spy_fill_between(
        self: matplotlib.axes.Axes, *args: object, **kwargs: object
    ) -> object:
        label = kwargs.get("label")
        if isinstance(label, str):
            captured_labels.append(label)
        return orig_fill_between(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(matplotlib.axes.Axes, "fill_between", _spy_fill_between)
    out = yield_mgmt.plot_yield_management(clamped, tmp_path / "clamped_yield.png")
    assert out.read_bytes().startswith(PNG_SIGNATURE)
    assert any("0.84" in label for label in captured_labels)
    assert not any("0.33" in label for label in captured_labels)


def test_yield_management_validation_errors() -> None:
    with pytest.raises(ValueError):
        yield_mgmt.calculate_yield_management(200.0, 200.0, 200.0, 80.0, 10.0)
    with pytest.raises(ValueError):
        yield_mgmt.calculate_yield_management(100.0, 300.0, 150.0, 50.0, 10.0, 60.0, 50.0)
    with pytest.raises(ValueError):
        yield_mgmt.calculate_yield_management(100.0, 300.0, 150.0, 50.0, 0.0)
    with pytest.raises(ValueError):
        yield_mgmt.calculate_yield_management(float("nan"), 300.0, 150.0, 50.0, 10.0)


# ---------------------------------------------------------------------------
# 8. freemium_tier_economics_calculator
# ---------------------------------------------------------------------------


def test_freemium_cell_economics_and_baselines() -> None:
    res = freemium.calculate_freemium_economics(
        total_users=100000.0,
        paid_conversion_pct=5.0,
        paid_price=15.0,
        paid_vc=2.0,
        free_vc=0.40,
        monthly_churn_pct=4.0,
        ad_cpm=6.0,
        ads_per_free_user_per_month=50.0,
        ad_rev_share_pct=70.0,
    )
    assert res.cell_size == pytest.approx(20.0)
    assert res.free_users_per_paid == pytest.approx(19.0)
    assert res.ad_revenue_per_free_user == pytest.approx(0.21)
    assert res.arppu == pytest.approx(15.0)
    assert res.arpu == pytest.approx(0.05 * 15.0 + 0.95 * 0.21)
    assert res.monthly_net_cell_contribution == pytest.approx(9.39)
    assert res.cell_clv == pytest.approx(9.39 / 0.04)
    assert res.pure_sub_net_margin_pct == pytest.approx((13.0 / 15.0) * 100.0)
    assert res.breakeven_conversion_pct is not None
    assert res.breakeven_conversion_pct < res.paid_conversion_pct

    # Self-funding ad tier (ad revenue > free VC) yields 0% break-even conversion and positive lift.
    ad_rich = freemium.calculate_freemium_economics(
        total_users=50000.0,
        paid_conversion_pct=4.0,
        paid_price=10.0,
        paid_vc=1.0,
        free_vc=0.20,
        monthly_churn_pct=5.0,
        ad_cpm=10.0,
        ads_per_free_user_per_month=60.0,
        ad_rev_share_pct=70.0,
        monthly_discount_rate_pct=1.0,
    )
    assert ad_rich.breakeven_conversion_pct == pytest.approx(0.0)
    assert ad_rich.monthly_contribution_delta > 0.0
    assert ad_rich.cell_clv == pytest.approx(ad_rich.monthly_net_cell_contribution / 0.06)

    # Unprofitable paid tier returns None for break-even (even if free tier is positive).
    unprof = freemium.calculate_freemium_economics(
        total_users=1000.0,
        paid_conversion_pct=10.0,
        paid_price=2.0,
        paid_vc=5.0,
        free_vc=0.50,
        monthly_churn_pct=5.0,
        ad_cpm=0.0,
    )
    assert unprof.breakeven_conversion_pct is None

    unprof_paid_profitable_free = freemium.calculate_freemium_economics(
        total_users=1000.0,
        paid_conversion_pct=10.0,
        paid_price=1.0,
        paid_vc=5.0,
        free_vc=0.10,
        monthly_churn_pct=5.0,
        ad_cpm=10.0,
        ads_per_free_user_per_month=60.0,
        ad_rev_share_pct=70.0,
    )
    assert unprof_paid_profitable_free.ad_revenue_per_free_user > 0.10
    assert unprof_paid_profitable_free.breakeven_conversion_pct is None

    zero_paid_margin = freemium.calculate_freemium_economics(
        total_users=1000.0,
        paid_conversion_pct=10.0,
        paid_price=5.0,
        paid_vc=5.0,
        free_vc=0.10,
        monthly_churn_pct=5.0,
        ad_cpm=10.0,
        ads_per_free_user_per_month=60.0,
        ad_rev_share_pct=70.0,
    )
    assert zero_paid_margin.breakeven_conversion_pct is None


def test_freemium_validation_errors() -> None:
    with pytest.raises(ValueError):
        freemium.calculate_freemium_economics(1000.0, 0.0, 10.0, 1.0, 0.1, 5.0)
    with pytest.raises(ValueError):
        freemium.calculate_freemium_economics(1000.0, 105.0, 10.0, 1.0, 0.1, 5.0)
    with pytest.raises(ValueError):
        freemium.calculate_freemium_economics(1000.0, 5.0, 10.0, 1.0, 0.1, 0.0)
    with pytest.raises(ValueError):
        freemium.calculate_freemium_economics(
            1000.0, 5.0, 10.0, 1.0, 0.1, 5.0, ad_rev_share_pct=120.0
        )
    with pytest.raises(ValueError):
        freemium.calculate_freemium_economics(float("nan"), 5.0, 10.0, 1.0, 0.1, 5.0)


# ---------------------------------------------------------------------------
# 9. skimming_vs_penetration_npv_calculator
# ---------------------------------------------------------------------------


def test_skimming_vs_penetration_exact_npv_and_monotonicity() -> None:
    res = skim_pen.calculate_skimming_vs_penetration(
        skim_prices=[100.0, 80.0],
        skim_volumes=[100.0, 150.0],
        pen_prices=[60.0, 60.0],
        pen_volumes=[200.0, 300.0],
        initial_vc=40.0,
        fixed_launch_investment=5000.0,
        wacc_pct=10.0,
        annual_cost_reduction_pct=10.0,
    )
    # Year 1 VC = 40, Year 2 VC = 36.
    skim_cf1 = (100.0 - 40.0) * 100.0  # 6000
    skim_cf2 = (80.0 - 36.0) * 150.0  # 6600
    expected_skim_npv = -5000.0 + skim_cf1 / 1.1 + skim_cf2 / (1.1**2)
    pen_cf1 = (60.0 - 40.0) * 200.0  # 4000
    pen_cf2 = (60.0 - 36.0) * 300.0  # 7200
    expected_pen_npv = -5000.0 + pen_cf1 / 1.1 + pen_cf2 / (1.1**2)

    assert res.skimming.npv == pytest.approx(expected_skim_npv)
    assert res.penetration.npv == pytest.approx(expected_pen_npv)
    assert res.npv_delta_skim_minus_pen == pytest.approx(expected_skim_npv - expected_pen_npv)
    assert res.recommended_strategy == "Skimming"

    # Higher WACC reduces NPV of positive cash flows.
    high_wacc = skim_pen.calculate_skimming_vs_penetration(
        [100.0, 80.0], [100.0, 150.0], [60.0, 60.0], [200.0, 300.0], 40.0, 5000.0, 20.0, 10.0
    )
    assert high_wacc.skimming.npv < res.skimming.npv

    # Identical schedules tie.
    tie = skim_pen.calculate_skimming_vs_penetration(
        [80.0], [100.0], [80.0], [100.0], 30.0, 1000.0, 8.0
    )
    assert tie.recommended_strategy == "Tie"


def test_skimming_vs_penetration_validation_errors() -> None:
    with pytest.raises(ValueError):
        skim_pen.calculate_skimming_vs_penetration([], [], [], [], 10.0, 100.0, 10.0)
    with pytest.raises(ValueError):
        skim_pen.calculate_skimming_vs_penetration(
            [100.0, 90.0], [10.0], [80.0, 70.0], [20.0, 30.0], 10.0, 100.0, 10.0
        )
    with pytest.raises(ValueError):
        skim_pen.calculate_skimming_vs_penetration(
            [100.0], [10.0], [80.0], [20.0], 10.0, 100.0, 10.0, annual_cost_reduction_pct=100.0
        )
    with pytest.raises(ValueError):
        skim_pen.calculate_skimming_vs_penetration(
            [float("nan")], [10.0], [80.0], [20.0], 10.0, 100.0, 10.0
        )


# ---------------------------------------------------------------------------
# 10. competitive_bidding_hhi_calculator
# ---------------------------------------------------------------------------


def test_competitive_bidding_gsp_and_hhi_exact() -> None:
    bid_res = bidding.calculate_optimal_logistic_bid(
        bid_cost=100.0, bid_midpoint=130.0, bid_slope=0.12
    )
    # Exact first-order condition identity: (b* - c) * slope * (1 - P(win|b*)) == 1.
    foc_lhs = (
        (bid_res.optimal_bid - bid_res.bid_cost)
        * bid_res.bid_slope
        * (1.0 - bid_res.win_probability_at_opt)
    )
    assert foc_lhs == pytest.approx(1.0, abs=1e-10)
    # Local strict maximum check.
    for delta in (-0.25, 0.25):
        alt_b = bid_res.optimal_bid + delta
        alt_exp = bidding.logistic_win_probability(alt_b, 130.0, 0.12) * (alt_b - 100.0)
        assert bid_res.expected_profit_at_opt > alt_exp

    gsp = bidding.calculate_gsp_auction_cpc(
        bid_self=4.0, qs_self=8.0, bid_next=3.0, qs_next=6.0, increment=0.01
    )
    assert gsp.ad_rank_self == pytest.approx(32.0)
    assert gsp.ad_rank_next == pytest.approx(18.0)
    assert gsp.clearing_cpc == pytest.approx(2.26)
    assert gsp.actual_cpc == pytest.approx(2.26)
    assert gsp.savings_vs_max_bid == pytest.approx(1.74)

    # Tight ad-rank tie caps actual CPC at bid_self.
    gsp_tied = bidding.calculate_gsp_auction_cpc(3.0, 6.0, 3.0, 6.0, increment=0.01)
    assert gsp_tied.actual_cpc == pytest.approx(3.0)

    hhi = bidding.calculate_hhi_merger((28.0, 22.0, 20.0, 15.0, 10.0, 5.0), (0, 1))
    assert hhi.pre_merger_hhi == pytest.approx(2018.0)
    assert hhi.delta_hhi == pytest.approx(1232.0)
    assert hhi.post_merger_hhi == pytest.approx(3250.0)
    assert hhi.post_merger_hhi == pytest.approx(hhi.pre_merger_hhi + hhi.delta_hhi)
    assert hhi.pre_concentration_tier == "Highly Concentrated"
    assert hhi.post_concentration_tier == "Highly Concentrated"
    assert "Presumptively Anticompetitive" in hhi.merger_scrutiny_flag

    # 2023 Guidelines: < 1,000 Unconcentrated.
    unconc = bidding.calculate_hhi_merger((5.0,) * 20, (0, 1))
    assert unconc.pre_concentration_tier == "Unconcentrated"
    assert unconc.post_concentration_tier == "Unconcentrated"
    assert unconc.merger_scrutiny_flag == "Low Concentration Concern"

    # 2023 Guidelines: 1,000..1,800 Moderately Concentrated + Elevated Scrutiny.
    moderate = bidding.calculate_hhi_merger((10.0,) * 10, (0, 1))
    assert moderate.pre_concentration_tier == "Moderately Concentrated"
    assert moderate.post_concentration_tier == "Moderately Concentrated"
    assert "Elevated Scrutiny" in moderate.merger_scrutiny_flag

    # 2023 Guidelines: combined share > 30% + Delta HHI > 100 triggers presumption even if <= 1,800.
    share_presumption = bidding.calculate_hhi_merger((25.0, 10.0, *(1.0,) * 65), (0, 1))
    assert share_presumption.pre_merger_hhi == pytest.approx(790.0)
    assert share_presumption.delta_hhi == pytest.approx(500.0)
    assert share_presumption.post_merger_hhi == pytest.approx(1290.0)
    assert share_presumption.pre_concentration_tier == "Unconcentrated"
    assert share_presumption.post_concentration_tier == "Moderately Concentrated"
    assert "Presumptively Anticompetitive" in share_presumption.merger_scrutiny_flag
    assert "Combined Share > 30%" in share_presumption.merger_scrutiny_flag


def test_competitive_bidding_validation_errors() -> None:
    with pytest.raises(ValueError):
        bidding.calculate_optimal_logistic_bid(-1.0, 100.0, 0.1)
    with pytest.raises(ValueError):
        bidding.calculate_optimal_logistic_bid(100.0, 130.0, 0.0)
    with pytest.raises(ValueError):
        bidding.calculate_gsp_auction_cpc(2.0, 5.0, 4.0, 5.0)
    with pytest.raises(ValueError):
        bidding.calculate_hhi_merger([50.0, 40.0], (0, 1))
    with pytest.raises(ValueError):
        bidding.calculate_hhi_merger([100.0], (0, 0))
    with pytest.raises(ValueError):
        bidding.calculate_hhi_merger([60.0, 40.0], (0, 0))
    with pytest.raises(ValueError):
        bidding.calculate_hhi_merger([60.0, float("nan")], (0, 1))


# ---------------------------------------------------------------------------
# End-to-End CLI Subprocess + Headless PNG Plot Verification (all 10)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("script_name", "graph_name"), ALL_CALCULATOR_GRAPHS)
def test_cli_no_plot_and_headless_png_generation(
    script_name: str, graph_name: str, tmp_path: Path
) -> None:
    script_path = REPO_ROOT / script_name

    # 1. CLI execution with --no_plot leaves zero PNGs.
    no_plot_proc = subprocess.run(
        [sys.executable, str(script_path), "--no_plot"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_plot_proc.returncode == 0, no_plot_proc.stderr
    assert ":" in no_plot_proc.stdout
    assert not (tmp_path / graph_name).exists()

    # 2. Default CLI execution renders a valid PNG inside tmp_path (never in repo root).
    plot_proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert plot_proc.returncode == 0, plot_proc.stderr
    png_file = tmp_path / graph_name
    assert png_file.is_file()
    raw = png_file.read_bytes()
    assert len(raw) > 1000
    assert raw.startswith(PNG_SIGNATURE)

    # Confirm zero stray PNGs polluted the repository root.
    assert not (REPO_ROOT / graph_name).exists()


def test_direct_in_process_main_and_plot_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise main() and plot_* directly in-process inside tmp_path for accurate coverage."""
    monkeypatch.chdir(tmp_path)

    assert opt_demand.main(["--linear_a=800", "--linear_b=8", "--unit_vc=15"]) == 0
    assert portfolio.main(["--relationship=substitute", "--cross_rate=0.4"]) == 0
    assert promo.main(["--baseline_price=120", "--baseline_vc=70", "--price_cut=-12"]) == 0
    assert vw_psm.main(["--convention=reversed"]) == 0
    assert bundling.main(["--vc_a=15", "--vc_b=25"]) == 0
    assert two_part.main(["--buyer_count=2"]) == 0
    assert yield_mgmt.main(["--capacity=150", "--high_units_sold=50", "--low_units_sold=80"]) == 0
    assert freemium.main(["--paid_conversion_pct=6.0", "--ad_cpm=5.0"]) == 0
    assert skim_pen.main(["--wacc_pct=12.0", "--annual_cost_reduction_pct=4.0"]) == 0
    assert bidding.main(["--bid_cost=80", "--bid_midpoint=110", "--bid_slope=0.15"]) == 0

    for _script_name, graph_name in ALL_CALCULATOR_GRAPHS:
        png = tmp_path / graph_name
        assert png.is_file()
        assert png.read_bytes().startswith(PNG_SIGNATURE)
        assert not (REPO_ROOT / graph_name).exists()


@pytest.mark.parametrize(("script_name", "_graph_name"), ALL_CALCULATOR_GRAPHS)
def test_pyodide_main_guard_does_not_raise_system_exit_on_zero(
    script_name: str,
    _graph_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running each calculator as __main__ must not raise SystemExit(0) for Pyodide."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [script_name, "--no_plot"])
    runpy.run_path(str(REPO_ROOT / script_name), run_name="__main__")
