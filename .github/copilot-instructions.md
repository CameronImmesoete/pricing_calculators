# Copilot Repository Instructions

This repository contains 10 standalone, Pyodide-ready Python calculators for pricing strategy and economics.

## Non-Negotiable Invariants

1. **Pyodide Runtime Boundary**: Root calculator modules may import only Python 3.11+ stdlib, `numpy`, and `matplotlib`. Never import sibling modules across calculators or introduce third-party runtime dependencies such as `scipy` or `pandas`.
2. **Strict Validation and Typing**: Every `calculate_*` function must have complete static type annotations (`mypy --strict` clean) and raise `ValueError` on `NaN`, `inf`, division-by-zero, or out-of-domain inputs.
3. **CLI Contract**: Every calculator exposes `--snake_case=value` flags with clean defaults, prints scannable `Label: value` stdout, supports `--no_plot`, and renders `<Name>_Graph.png` via `matplotlib.use("Agg")`, `plt.savefig(...)`, and `plt.close()`.
4. **Anti-License and Personal-Local CI Posture**: Do not add a `LICENSE` file. Do not add `.github/workflows/*.yml`. All verification runs locally via `uv run python scripts/check_all.py`.
5. **Clean-Room and Prose Hygiene**: Never include corporate case-study brand names, academic institution or curriculum references, private emails, local OS user paths, secrets, em/en dashes, spaced double hyphens, exclamation marks in prose, or banned filler words. Keep YAML frontmatter valid on every `docs/**/*.md` file.

## Required Verification Before Completing Work

Run `uv run python scripts/check_all.py` and confirm all six gates exit with code 0 and leave zero stray PNG files in the repository root.
