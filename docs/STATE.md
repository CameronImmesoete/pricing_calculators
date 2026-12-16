---
title: Repository State Ledger
audience: Maintainers and coding agents
last_reviewed: 2026-12-16
review_cadence_days: 90
owner: CameronImmesoete
---

# Repository State Ledger

Tracks current implementation status, verified milestones, and open work for `pricing_calculators`.

## Current Status

- **Suite Scope**: 10 of 10 standalone Pyodide-ready pricing calculators implemented at repository root.
- **Governance Scaffolding**: `.github/CODEOWNERS`, `.github/dependabot.yml`, PR/issue templates, Copilot instruction and review guides, `README.md`, `AGENTS.md`, `CONTRIBUTING.md`, `SECURITY.md`, and `docs/` contracts in place.
- **Local Quality Gates**: `scripts/check_repo_policy.py`, `scripts/check_public_leaks.py`, and `scripts/check_all.py` active with mutation tests in `tests/test_gates.py`.
- **Policy Posture**: All Rights Reserved (no `LICENSE` file) and personal-local verification (no `.github/workflows/*.yml`).

## Calculator Inventory

| # | Module | Chart Output | Status |
| --- | --- | --- | --- |
| 1 | `optimal_price_demand_calculator.py` | `Optimal_Price_Demand_Graph.png` | Implemented |
| 2 | `portfolio_cross_price_calculator.py` | `Portfolio_Cross_Price_Graph.png` | Implemented |
| 3 | `promotion_breakeven_calculator.py` | `Promotion_Breakeven_Graph.png` | Implemented |
| 4 | `van_westendorp_psm_calculator.py` | `Van_Westendorp_PSM_Graph.png` | Implemented |
| 5 | `bundling_strategy_calculator.py` | `Bundling_Strategy_Graph.png` | Implemented |
| 6 | `two_part_tariff_calculator.py` | `Two_Part_Tariff_Graph.png` | Implemented |
| 7 | `yield_management_capacity_calculator.py` | `Yield_Management_Graph.png` | Implemented |
| 8 | `freemium_tier_economics_calculator.py` | `Freemium_Tier_Economics_Graph.png` | Implemented |
| 9 | `skimming_vs_penetration_npv_calculator.py` | `Skimming_vs_Penetration_NPV_Graph.png` | Implemented |
| 10 | `competitive_bidding_hhi_calculator.py` | `Competitive_Bidding_Graph.png` | Implemented |

## Next Milestones

- Adversarial code-review remediation completed across all 12 findings (mixed bundling no-arbitrage and spanning-tree IC chains, TOML-parsed lockfile provenance and generic leak scanner, promotion loss-leader/substitution guards, Van Westendorp reversed IDP and coherence checks, below-MC Schmalensee two-part tariffs, 2023 DOJ/FTC HHI thresholds, freemium negative paid margin guard, isoelastic overflow/plot bounds, yield management clamped spill-tail label, and Pyodide-safe `__main__` guards).
- Initial commit and publication to GitHub repository paired with `https://immesoete.cam/tools/pricing/`.
