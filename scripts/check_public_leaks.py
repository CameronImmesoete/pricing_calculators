"""Public-leak, containment hygiene, and lockfile provenance scanner.

Scans repository text files for secrets, private keys, AWS ARNs, OS user paths,
generic internal TLDs, unexpected email domains, optional local denylist entries
(.leak-denylist.local), and verifies strict TOML-parsed PyPI provenance in uv.lock.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from pathlib import Path
from urllib.parse import urlparse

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

BINARY_SUFFIXES: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".pyc", ".pyo", ".whl", ".zip", ".gz"}
)

LOCAL_DENYLIST_FILENAME: str = ".leak-denylist.local"

ALLOWED_EMAIL_DOMAINS: frozenset[str] = frozenset({"immesoete.cam"})

ALLOWED_REGISTRY_HOSTS: frozenset[str] = frozenset({"pypi.org", "files.pythonhosted.org"})

ALLOWED_ROOT_EDITABLE_PACKAGE: str = "pricing-calculators"

_FORBIDDEN_SOURCE_KEYS: frozenset[str] = frozenset(
    {"path", "directory", "git", "url", "index", "virtual"}
)

_FORBIDDEN_URL_SCHEMES: tuple[str, ...] = ("file://", "ssh://", "git+", "http://")

_SHA256_HASH_REGEX = re.compile(r"^sha256:[0-9a-f]{64}$")


def _join(parts: tuple[str, ...]) -> str:
    return "".join(parts)


# Patterns are assembled from split string parts so this scanner contains zero
# literal secret tokens and can scan 100% of repository files without self-exemptions.
_SECRET_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "GitHub personal/OAuth token",
        re.compile(r"\b(?:" + "|".join("gh" + c + "_" for c in "pousr") + r")[A-Za-z0-9_]{20,}\b"),
    ),
    (
        "GitHub fine-grained PAT",
        re.compile(r"\b" + _join(("github", "_pat_")) + r"[A-Za-z0-9_]{20,}\b"),
    ),
    (
        "AWS access key ID",
        re.compile(r"\b(?:" + _join(("AK", "IA")) + "|" + _join(("AS", "IA")) + r")[0-9A-Z]{16}\b"),
    ),
    (
        "AWS ARN",
        re.compile(
            r"\b" + _join(("arn:", "aws")) + r"(?:-[a-z]+)?:[a-z0-9-]+:[a-z0-9-]*:\d{0,12}:"
        ),
    ),
    (
        "PEM private key header",
        re.compile(_join(("-----BEGIN ",)) + r"[A-Z0-9 ]*" + _join(("PRIVATE ", "KEY-----"))),
    ),
    (
        "Slack token",
        re.compile(r"\b" + _join(("xo", "x")) + r"[baprs]-[0-9A-Za-z-]{10,}\b"),
    ),
    (
        "Stripe secret key",
        re.compile(r"\b" + _join(("sk", "_")) + r"(?:live|test)_[0-9A-Za-z]{16,}\b"),
    ),
    (
        "Provider API secret key",
        re.compile(r"\b" + _join(("sk", "-")) + r"[0-9A-Za-z_-]{20,}\b"),
    ),
)

_OS_PATH_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "Windows OS user path",
        re.compile(r"[A-Za-z]:[\\/]" + _join(("Use", "rs")) + r"[\\/][^\s\"']+"),
    ),
    (
        "macOS user path",
        re.compile(r"(?<![A-Za-z0-9_])/" + _join(("Use", "rs")) + r"/[A-Za-z0-9._-]+/"),
    ),
    (
        "Linux home user path",
        re.compile(r"(?<![A-Za-z0-9_])/" + _join(("ho", "me")) + r"/[A-Za-z0-9._-]+/"),
    ),
)

_INTERNAL_HOST_REGEX = re.compile(
    r"(?<![A-Za-z0-9_.-])[a-z0-9](?:[a-z0-9-]*[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*\."
    r"(?:"
    + "|".join(
        (
            _join(("inter", "nal")),
            _join(("lo", "cal")),
            _join(("co", "rp")),
            _join(("intra", "net")),
        )
    )
    + r")(?:\.[a-z]{2,})?\b",
    re.IGNORECASE,
)

_EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@([A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")


def _iter_text_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if not path.is_file():
            continue
        if path.name == LOCAL_DENYLIST_FILENAME:
            continue
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        files.append(path)
    return files


def _load_local_denylist(root: Path) -> list[tuple[str, re.Pattern[str]]]:
    """Load optional gitignored local denylist terms from .leak-denylist.local."""
    denylist_path = root / LOCAL_DENYLIST_FILENAME
    if not denylist_path.is_file():
        return []

    rules: list[tuple[str, re.Pattern[str]]] = []
    for raw_line in denylist_path.read_text(encoding="utf-8").splitlines():
        term = raw_line.strip()
        if not term or term.startswith("#"):
            continue
        prefix = r"\b" if term[0].isalnum() else ""
        suffix = r"\b" if term[-1].isalnum() else ""
        pattern = re.compile(prefix + re.escape(term) + suffix, re.IGNORECASE)
        rules.append((f"local denylist rule #{len(rules) + 1}", pattern))
    return rules


def _is_allowed_pypi_url(url: object) -> bool:
    """Validate that a lockfile URL uses HTTPS on an allowed official PyPI host."""
    if not isinstance(url, str):
        return False
    stripped = url.strip()
    lowered = stripped.lower()
    if any(lowered.startswith(scheme) for scheme in _FORBIDDEN_URL_SCHEMES):
        return False
    parsed = urlparse(stripped)
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None or parsed.port is not None:
        return False
    host = (parsed.hostname or "").lower()
    return host in ALLOWED_REGISTRY_HOSTS


def _validate_source_table(
    pkg_label: str,
    source: object,
    *,
    allow_root_editable: bool,
) -> list[str]:
    """Validate a uv.lock package or dependency source mapping."""
    if not isinstance(source, dict) or not source:
        return [f"uv.lock: {pkg_label} has missing or invalid source table."]

    findings: list[str] = []
    source_keys = {str(k) for k in source}

    forbidden_present = sorted(source_keys & _FORBIDDEN_SOURCE_KEYS)
    if forbidden_present:
        findings.append(
            f"uv.lock: {pkg_label} uses forbidden source key(s): {', '.join(forbidden_present)}."
        )
        return findings

    if len(source) != 1:
        findings.append(
            f"uv.lock: {pkg_label} source must contain exactly one key, got {sorted(source_keys)}."
        )
        return findings

    if "editable" in source:
        if allow_root_editable and source["editable"] == ".":
            return []
        findings.append(
            f"uv.lock: {pkg_label} has disallowed editable source {source['editable']!r}."
        )
        return findings

    if "registry" in source:
        reg_url = source["registry"]
        if not _is_allowed_pypi_url(reg_url):
            findings.append(
                f"uv.lock: {pkg_label} uses non-PyPI registry URL: {reg_url!r}."
            )
        return findings

    findings.append(
        f"uv.lock: {pkg_label} uses unsupported source key(s): {sorted(source_keys)}."
    )
    return findings


def _validate_artifact(pkg_name: str, artifact_label: str, entry: object) -> list[str]:
    """Validate a single sdist or wheel artifact record in uv.lock."""
    if not isinstance(entry, dict):
        return [f"uv.lock: package '{pkg_name}' {artifact_label} must be a TOML table."]

    findings: list[str] = []
    forbidden_keys = sorted({str(k) for k in entry} & (_FORBIDDEN_SOURCE_KEYS - {"url"}))
    if forbidden_keys:
        findings.append(
            f"uv.lock: package '{pkg_name}' {artifact_label} contains forbidden key(s): "
            f"{', '.join(forbidden_keys)}."
        )

    url = entry.get("url")
    if not _is_allowed_pypi_url(url):
        findings.append(
            f"uv.lock: package '{pkg_name}' {artifact_label} has non-PyPI artifact URL: {url!r}."
        )

    artifact_hash = entry.get("hash")
    if not isinstance(artifact_hash, str) or not _SHA256_HASH_REGEX.match(artifact_hash):
        findings.append(
            f"uv.lock: package '{pkg_name}' {artifact_label} has invalid sha256 hash: "
            f"{artifact_hash!r}."
        )

    size = entry.get("size")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        findings.append(
            f"uv.lock: package '{pkg_name}' {artifact_label} has invalid positive int size: "
            f"{size!r}."
        )

    return findings


def _check_uv_lock_provenance(root: Path) -> list[str]:
    """Parse uv.lock with tomllib and enforce strict PyPI provenance and integrity checks."""
    lock_path = root / "uv.lock"
    if not lock_path.is_file():
        return ["uv.lock: required lockfile is missing."]

    text = lock_path.read_text(encoding="utf-8")
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return [f"uv.lock: invalid TOML syntax: {exc}"]

    findings: list[str] = []
    packages = data.get("package")
    if not isinstance(packages, list) or not packages:
        return ["uv.lock: missing or empty [[package]] entries."]

    for idx, pkg in enumerate(packages):
        if not isinstance(pkg, dict):
            findings.append(f"uv.lock: package[{idx}] must be a TOML table.")
            continue

        raw_name = pkg.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            findings.append(f"uv.lock: package[{idx}] is missing a valid string 'name'.")
            continue
        pkg_name = raw_name.strip()

        is_root_pkg = pkg_name == ALLOWED_ROOT_EDITABLE_PACKAGE
        source = pkg.get("source")
        findings.extend(
            _validate_source_table(
                f"package '{pkg_name}'",
                source,
                allow_root_editable=is_root_pkg,
            )
        )

        # Validate inline sources inside dependency declarations if present.
        for dep_section in ("dependencies", "dev-dependencies", "optional-dependencies"):
            dep_value = pkg.get(dep_section)
            dep_lists: list[object] = []
            if isinstance(dep_value, list):
                dep_lists.append(dep_value)
            elif isinstance(dep_value, dict):
                dep_lists.extend(dep_value.values())
            for dep_list in dep_lists:
                if not isinstance(dep_list, list):
                    continue
                for dep in dep_list:
                    if isinstance(dep, dict) and "source" in dep:
                        dep_name = str(dep.get("name", "<unknown>"))
                        findings.extend(
                            _validate_source_table(
                                f"package '{pkg_name}' {dep_section} '{dep_name}'",
                                dep["source"],
                                allow_root_editable=(dep_name == ALLOWED_ROOT_EDITABLE_PACKAGE),
                            )
                        )

        is_registry_pkg = isinstance(source, dict) and "registry" in source
        has_sdist = "sdist" in pkg
        has_wheels = "wheels" in pkg

        if has_sdist:
            findings.extend(_validate_artifact(pkg_name, "sdist", pkg["sdist"]))

        wheel_count = 0
        if has_wheels:
            wheels = pkg["wheels"]
            if not isinstance(wheels, list):
                findings.append(f"uv.lock: package '{pkg_name}' wheels must be a TOML list.")
            else:
                wheel_count = len(wheels)
                for w_idx, wheel in enumerate(wheels):
                    findings.extend(_validate_artifact(pkg_name, f"wheels[{w_idx}]", wheel))

        if is_registry_pkg and not has_sdist and wheel_count == 0:
            findings.append(
                f"uv.lock: registry package '{pkg_name}' must declare an sdist or wheel."
            )

    return findings


def check_public_leaks(root: Path) -> list[str]:
    """Scan all repository files under ``root`` for secrets, leaks, and lockfile provenance."""
    findings: list[str] = []
    local_denylist = _load_local_denylist(root)

    for path in _iter_text_files(root):
        rel_posix = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        for line_no, line in enumerate(text.splitlines(), start=1):
            for label, pattern in _SECRET_RULES:
                if pattern.search(line):
                    findings.append(f"{rel_posix}:{line_no}: potential secret detected ({label}).")

            for label, pattern in _OS_PATH_RULES:
                if pattern.search(line):
                    findings.append(
                        f"{rel_posix}:{line_no}: local OS user path detected ({label})."
                    )

            if _INTERNAL_HOST_REGEX.search(line):
                findings.append(f"{rel_posix}:{line_no}: internal hostname detected.")

            for email_match in _EMAIL_REGEX.finditer(line):
                domain = email_match.group(1).lower()
                if domain not in ALLOWED_EMAIL_DOMAINS:
                    findings.append(
                        f"{rel_posix}:{line_no}: unexpected email domain '{domain}' detected."
                    )

            for label, pattern in local_denylist:
                if pattern.search(line):
                    findings.append(f"{rel_posix}:{line_no}: local denylist match ({label}).")

    findings.extend(_check_uv_lock_provenance(root))
    return findings


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description=(
            "Scan repository for secrets, OS paths, internal hosts, unexpected emails, "
            "optional local denylist entries, and PyPI lockfile provenance."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory to inspect",
    )
    args = parser.parse_args(argv)

    findings = check_public_leaks(args.root.resolve())
    if findings:
        print(f"Public leak check FAILED ({len(findings)} finding(s)):")
        for item in findings:
            print(f"  - {item}")
        return 1

    print("Public leak check PASSED (0 findings, 100% PyPI lockfile provenance).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
