# Pricing Calculators

Standalone, Pyodide-ready Python calculators for quantitative pricing strategy, demand modeling, product-line economics, bundling, nonlinear tariffs, yield management, freemium unit economics, lifecycle NPV comparison, and competitive auctions.

Interactive browser builds are hosted at [https://immesoete.cam/tools/pricing/](https://immesoete.cam/tools/pricing/).

## Design Principles

- **Standalone Pyodide Runtime**: Each calculator is a self-contained root-level module using only Python 3.11+ standard library, `numpy`, and `matplotlib` (pre-bundled in Pyodide v0.23.4).
- **Strict Numerical Validation**: Every `calculate_*` function validates finite, in-domain inputs and raises `ValueError` on `NaN`, `inf`, division-by-zero, or out-of-domain values.
- **Consistent CLI Interface**: Every script accepts `--snake_case=value` options with clean defaults, prints scannable `Label: value` lines, generates `<Name>_Graph.png` via headless `Agg` rendering, and supports `--no_plot`.

## Calculator Suite

| Calculator | Core Model | Primary Inputs | Primary Outputs | Generated Chart |
| --- | --- | --- | --- | --- |
| `optimal_price_demand_calculator.py` | Linear, Isoelastic, and Semi-Log Optimal Pricing + Lerner Diagnostic | Demand parameters (`a`, `b`, `k`, `epsilon`), `unit_vc`, arc observations, current price and elasticity | Optimal prices `P*`, quantities `Q*`, max profits, arc elasticity, Lerner Index vs `-1/epsilon` | `Optimal_Price_Demand_Graph.png` |
| `portfolio_cross_price_calculator.py` | Complementary and Substitute Portfolio Pricing | `relationship`, linear demand (`a`, `b`), `focal_vc`, `cross_rate`, `related_margin` | Effective VC, standalone vs portfolio optimal price, quantity, focal profit, total portfolio profit, lift | `Portfolio_Cross_Price_Graph.png` |
| `promotion_breakeven_calculator.py` | Promotion Break-Even Volume and Contribution Indifference | `baseline_price`, `baseline_vc`, `price_cut`, `vc_change`, complement attach/margin, `price_increase`, substitution rate/margin | Required % volume increase across three cut scenarios; max tolerable % volume loss across two hike scenarios | `Promotion_Breakeven_Graph.png` |
| `van_westendorp_psm_calculator.py` | Van Westendorp Price Sensitivity Meter (PSM) | `prices`, cumulative response shares for `too_cheap`, `bargain`, `expensive`, `too_expensive`, `convention` | Linearly interpolated PMC, OPP, IDP, PME, and Acceptable Price Range `[PMC, PME]` | `Van_Westendorp_PSM_Graph.png` |
| `bundling_strategy_calculator.py` | Pure Components vs Pure Bundling vs Mixed Bundling Optimizer | 3+ segments (`name:size:wtp_a:wtp_b`), `vc_a`, `vc_b` | Exact optimal prices, total revenue, total profit, segment assignments, best regime | `Bundling_Strategy_Graph.png` |
| `two_part_tariff_calculator.py` | Homogeneous and Two-Segment Two-Part Tariff Optimizer | Homogeneous (`demand_a`, `demand_b`, `unit_vc`), light/heavy segment counts and demands | Uniform monopoly vs optimal `(F*, p*)` tariff, total profit, consumer surplus capture % | `Two_Part_Tariff_Graph.png` |
| `yield_management_capacity_calculator.py` | Capacity-Constrained Yield Management and Littlewood's Rule | `capacity`, `rack_rate`, `discount_rate`, normal high-fare demand `(mean, std)`, realized units sold | Occupancy, ARR, RevPAR, Price Efficiency, Revenue Opportunity Efficiency, `y*`, booking limit `C - y*` | `Yield_Management_Graph.png` |
| `freemium_tier_economics_calculator.py` | Freemium Cell Economics, SaaS ARPPU/ARPU, and Ad-Supported Tier | `total_users`, `paid_conversion_pct`, `paid_price`, `paid_vc`, `free_vc`, `monthly_churn_pct`, ad CPM/impressions/share | Cell size (`1/c`), monthly cell contribution, cell CLV, ARPPU, ARPU, ad revenue/user, net margin vs pure subscription | `Freemium_Tier_Economics_Graph.png` |
| `skimming_vs_penetration_npv_calculator.py` | Skimming vs Penetration Multi-Period NPV Comparison | Multi-year price and volume schedules, `initial_vc`, `annual_cost_reduction_pct`, `fixed_launch_investment`, `wacc_pct` | Period revenues, contributions, discounted cash flows, cumulative NPV, NPV delta, recommended strategy | `Skimming_vs_Penetration_NPV_Graph.png` |
| `competitive_bidding_hhi_calculator.py` | Logistic Competitive Bidding, GSP Ad Auction CPC, and HHI Merger Concentration | Cost/midpoint/slope for bidding; focal and next bids/quality scores; firm market shares and merging indices | Optimal bid `b*`, win probability, expected profit; GSP clearing/actual CPC; pre-HHI, Delta HHI, post-HHI, scrutiny tier | `Competitive_Bidding_Graph.png` |

## Local Setup and Usage

Install dependencies with [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync --all-extras
```

Run any calculator with default values (generates its PNG chart in the current directory):

```bash
uv run python optimal_price_demand_calculator.py
```

Run without generating a chart or pass custom flags:

```bash
uv run python optimal_price_demand_calculator.py --linear_a=1200 --linear_b=8 --unit_vc=25 --no_plot
uv run python portfolio_cross_price_calculator.py --relationship=substitute --cross_rate=0.35 --related_margin=40 --no_plot
uv run python bundling_strategy_calculator.py --vc_a=20 --vc_b=30 --no_plot
```

## Local Verification Gates

This repository uses a personal-local verification policy (no external CI workflows). Run the full six-gate suite before opening a pull request:

```bash
uv run python scripts/check_all.py
```

The runner checks `ruff`, `mypy --strict`, `pytest` with at least 90% coverage, CLI smoke execution across all 10 calculators, repository policy compliance, and public-leak hygiene.

## Rights Notice

All Rights Reserved. Copyright (c) 2026 Cameron Immesoete. No open-source license is granted by this repository. Viewing public source code does not grant permission to copy, redistribute, modify, or use the code in derivative works without explicit written consent from the author.
