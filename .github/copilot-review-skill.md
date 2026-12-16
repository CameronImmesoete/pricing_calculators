# Copilot Code Review Skill

Use this checklist when reviewing pull requests in `pricing_calculators`.

## Review Dimensions

1. **Mathematical Correctness**: Verify closed-form identities (for example, Lerner optimality `(P - VC)/P == -1/epsilon`, exact bundling IC/IR dominance, two-part tariff surplus capture, Littlewood's critical fractile, logistic bid first-order condition, and HHI additivity `post == pre + 2 * s1 * s2`).
2. **Input Validation**: Confirm `NaN`, `inf`, zero denominators, negative counts/costs, invalid probability bounds, and mismatched series lengths all raise `ValueError`.
3. **Pyodide Independence**: Confirm every root `*_calculator.py` file runs standalone using only Python 3.11+ stdlib, `numpy`, and `matplotlib`, with headless `matplotlib.use("Agg")` plotting and `plt.close()` cleanup.
4. **Repository Policy and Leak Hygiene**: Confirm zero `LICENSE` file, zero `.github/workflows/*.yml`, zero em/en dashes or exclamation marks in Markdown prose, valid YAML frontmatter on `docs/**/*.md`, zero forbidden clean-room terms, zero private paths or secrets, and 100% PyPI provenance in `uv.lock`.
5. **Tests and Coverage**: Confirm `uv run python scripts/check_all.py` passes with zero lint/type warnings, at least 90% coverage, real CLI subprocess tests, headless PNG verification in `tmp_path`, and mutation tests for policy and leak gates.
