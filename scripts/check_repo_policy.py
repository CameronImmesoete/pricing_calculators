"""Repository policy enforcement gate for pricing_calculators.

Dynamically scans all Markdown files for YAML frontmatter (under docs/),
forbids em/en dashes, spaced double hyphens, exclamation marks in prose,
and banned filler words, and enforces the anti-license, personal-local CI,
and required governance scaffolding posture.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SKIP_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "build",
        "dist",
        "htmlcov",
    }
)

REQUIRED_GOVERNANCE_FILES: tuple[str, ...] = (
    "README.md",
    "AGENTS.md",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "pyproject.toml",
    ".python-version",
    ".gitignore",
    ".github/CODEOWNERS",
    ".github/dependabot.yml",
    ".github/PULL_REQUEST_TEMPLATE.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
    ".github/copilot-instructions.md",
    ".github/copilot-review-skill.md",
    "docs/QUALITY_CONTRACT.md",
    "docs/STATE.md",
    "docs/plans/initial-suite-architecture.md",
)

REQUIRED_CALCULATORS: tuple[str, ...] = (
    "optimal_price_demand_calculator.py",
    "portfolio_cross_price_calculator.py",
    "promotion_breakeven_calculator.py",
    "van_westendorp_psm_calculator.py",
    "bundling_strategy_calculator.py",
    "two_part_tariff_calculator.py",
    "yield_management_capacity_calculator.py",
    "freemium_tier_economics_calculator.py",
    "skimming_vs_penetration_npv_calculator.py",
    "competitive_bidding_hhi_calculator.py",
)

REQUIRED_FRONTMATTER_KEYS: tuple[str, ...] = (
    "title",
    "audience",
    "last_reviewed",
    "review_cadence_days",
    "owner",
)

BANNED_FILLER_WORDS: tuple[str, ...] = (
    "delve",
    "tapestry",
    "leverage",
    "synergy",
    "game-changer",
    "revolutionary",
    "cutting-edge",
    "seamless",
    "seamlessly",
    "effortless",
    "effortlessly",
    "empower",
    "unleash",
    "supercharge",
    "streamline",
    "holistic",
    "paradigm",
    "world-class",
    "best-in-class",
    "state-of-the-art",
    "next-generation",
    "utilize",
    "facilitate",
    "paramount",
    "pivotal",
    "realm",
    "embark",
    "foster",
    "testament",
    "vibrant",
    "meticulous",
    "comprehensive",
)

_FILLER_REGEX = re.compile(
    r"\b(?:" + "|".join(re.escape(w) for w in BANNED_FILLER_WORDS) + r")\b",
    re.IGNORECASE,
)
_SPACED_DOUBLE_HYPHEN_REGEX = re.compile(r"(?:^|\s)--(?:\s|$)")
_INLINE_CODE_REGEX = re.compile(r"`[^`]*`")
_HTML_COMMENT_REGEX = re.compile(r"<!--.*?-->", re.DOTALL)
_DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _iter_repo_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if path.is_file():
            files.append(path)
    return files


def _strip_frontmatter(text: str) -> tuple[dict[str, str] | None, str, int]:
    """Parse leading YAML frontmatter if present. Returns (fields, body, body_start_line)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text, 1

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return None, text, 1

    fields: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or ":" not in stripped:
            continue
        key, _, val = stripped.partition(":")
        fields[key.strip()] = val.strip().strip('"').strip("'")

    body = "\n".join(lines[end_idx + 1 :])
    return fields, body, end_idx + 2


def _extract_prose_lines(body: str, start_line: int) -> list[tuple[int, str]]:
    """Return (1-based line_number, prose_text) excluding fenced code and inline code."""
    cleaned_body = _HTML_COMMENT_REGEX.sub(
        lambda m: "\n" * m.group(0).count("\n"),
        body,
    )
    prose_lines: list[tuple[int, str]] = []
    in_fence = False
    for offset, raw_line in enumerate(cleaned_body.splitlines()):
        stripped = raw_line.strip()
        if stripped.startswith("```") or stripped.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        no_inline = _INLINE_CODE_REGEX.sub("", raw_line)
        prose_lines.append((start_line + offset, no_inline))
    return prose_lines


def _check_docs_frontmatter(rel_posix: str, fields: dict[str, str] | None) -> list[str]:
    findings: list[str] = []
    if fields is None:
        return [f"{rel_posix}: missing YAML frontmatter block."]

    for key in REQUIRED_FRONTMATTER_KEYS:
        if not fields.get(key):
            findings.append(f"{rel_posix}: missing required frontmatter key '{key}'.")

    last_reviewed = fields.get("last_reviewed", "")
    if last_reviewed and not _DATE_REGEX.match(last_reviewed):
        findings.append(
            f"{rel_posix}: frontmatter 'last_reviewed' must be YYYY-MM-DD, got {last_reviewed!r}."
        )

    cadence = fields.get("review_cadence_days", "")
    if cadence:
        try:
            cadence_int = int(cadence)
            if cadence_int <= 0:
                raise ValueError
        except ValueError:
            findings.append(
                f"{rel_posix}: frontmatter 'review_cadence_days' must be positive int, "
                f"got {cadence!r}."
            )

    owner = fields.get("owner", "")
    if owner and owner != "CameronImmesoete":
        findings.append(
            f"{rel_posix}: frontmatter 'owner' must be 'CameronImmesoete', got {owner!r}."
        )

    return findings


def check_repo_policy(root: Path) -> list[str]:
    """Run all repository policy checks against ``root`` and return violation messages."""
    findings: list[str] = []

    # 1. Anti-license check (Pillar 5: strict All Rights Reserved posture).
    all_files = _iter_repo_files(root)
    for path in all_files:
        upper_stem = path.stem.upper()
        upper_name = path.name.upper()
        if (
            upper_stem in ("LICENSE", "LICENCE", "COPYING")
            or upper_name.startswith("LICENSE.")
            or upper_name.startswith("LICENCE.")
        ):
            rel = path.relative_to(root).as_posix()
            findings.append(f"{rel}: forbidden LICENSE file detected (All Rights Reserved policy).")

    # 2. Personal-local CI check (no .github/workflows).
    workflows_dir = root / ".github" / "workflows"
    if workflows_dir.exists():
        findings.append(
            ".github/workflows: forbidden workflow directory detected (personal-local CI policy)."
        )

    # 3. Required governance files and calculators present.
    for rel_file in (*REQUIRED_GOVERNANCE_FILES, *REQUIRED_CALCULATORS):
        if not (root / rel_file).is_file():
            findings.append(f"{rel_file}: required repository file is missing.")

    # 4. Dynamic Markdown policy checks across every .md file in the repo.
    md_files = [p for p in all_files if p.suffix.lower() == ".md"]
    for md_path in md_files:
        rel_posix = md_path.relative_to(root).as_posix()
        text = md_path.read_text(encoding="utf-8")

        if "\u2014" in text:
            findings.append(f"{rel_posix}: forbidden em dash (U+2014) found.")
        if "\u2013" in text:
            findings.append(f"{rel_posix}: forbidden en dash (U+2013) found.")

        fields, body, body_start_line = _strip_frontmatter(text)
        if rel_posix.startswith("docs/"):
            findings.extend(_check_docs_frontmatter(rel_posix, fields))

        for line_no, prose in _extract_prose_lines(body, body_start_line):
            if _SPACED_DOUBLE_HYPHEN_REGEX.search(prose):
                findings.append(f"{rel_posix}:{line_no}: forbidden spaced '--' in prose.")
            if "!" in prose:
                findings.append(f"{rel_posix}:{line_no}: forbidden exclamation mark '!' in prose.")
            match = _FILLER_REGEX.search(prose)
            if match is not None:
                findings.append(
                    f"{rel_posix}:{line_no}: banned filler word '{match.group(0)}' in prose."
                )

    return findings


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="Verify repository governance and Markdown policy."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory to inspect",
    )
    args = parser.parse_args(argv)

    findings = check_repo_policy(args.root.resolve())
    if findings:
        print(f"Repository policy check FAILED ({len(findings)} finding(s)):")
        for item in findings:
            print(f"  - {item}")
        return 1

    print("Repository policy check PASSED (0 findings).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
