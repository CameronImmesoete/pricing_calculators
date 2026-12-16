# AGENTS.md

Operating contract for autonomous coding agents working in `pricing_calculators`.

## Repository Purpose

`pricing_calculators` hosts 10 standalone, Pyodide-ready Python calculators for quantitative pricing analysis, paired with strict local quality, policy, and leak-prevention gates.

## Four-Way Checks and Balances

Every non-trivial change keeps four surfaces synchronized so none self-certifies:

1. **Code**: Pure, strictly typed `calculate_*` functions with finite/domain input guards, `--snake_case=value` CLI arguments, scannable `Label: value` stdout, and headless Agg plotting (`plt.savefig(...)` + `plt.close()`).
2. **Tests**: Analytical closed-form tests, invalid-input `ValueError` tests, property/monotonicity invariants, real CLI subprocess tests, headless PNG verification in `tmp_path`, and mutation/false-green tests for repository gates.
3. **Docs**: Keep `README.md` accurate and preserve required YAML frontmatter (`title`, `audience`, `last_reviewed`, `review_cadence_days`, `owner`) on every file under `docs/**/*.md`.
4. **Plan and State Ledger**: Record architecture decisions in `docs/plans/` and update `docs/STATE.md` as milestones land.

## Repository Layout

- Root `*_calculator.py`: 10 standalone calculators (imports restricted strictly to Python 3.11+ stdlib, `numpy`, and `matplotlib`).
- `scripts/check_repo_policy.py`: Markdown prose rules, frontmatter validation, anti-license check, no-workflows check, governance presence check.
- `scripts/check_public_leaks.py`: Secret/credential scan, OS path scan, internal TLD scan, email scan, optional local `.leak-denylist.local` support, and TOML-parsed `uv.lock` PyPI provenance verification.
- `scripts/check_all.py`: Sequential runner for all six local verification gates.
- `tests/test_calculators.py`: Unit, property, CLI, and plotting tests for all 10 calculators.
- `tests/test_gates.py`: Mutation tests proving policy and leak gates reject injected violations.
- `docs/`: Quality contract, state ledger, and architecture plans.
- `.github/`: `CODEOWNERS`, `dependabot.yml`, PR/issue templates, and Copilot instruction/review guides.

## Hard Constraints

- **No `LICENSE` file**: Strict All Rights Reserved posture.
- **No `.github/workflows/*.yml`**: Personal-local verification policy.
- **Zero Stray Artifacts**: Tests must write temporary PNGs inside pytest `tmp_path` so zero `*_Graph.png` files pollute the repository root.
- **Clean-Room Hygiene**: Zero academic institution or curriculum names, zero third-party corporate case brands, zero secrets, zero local OS user paths, zero private emails, and zero AI model names.
- **Prose Hygiene**: Across all `.md` files, forbid em dashes, en dashes, spaced double hyphens, exclamation marks in prose, and banned filler words.

## Standard Commands

```bash
uv sync --all-extras
uv run python scripts/check_all.py
```
