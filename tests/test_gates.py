"""Mutation and false-green tests for repository policy and public-leak gates."""

from __future__ import annotations

from pathlib import Path

from scripts import check_all, check_public_leaks, check_repo_policy

VALID_FRONTMATTER = (
    "---\n"
    "title: Sample Doc\n"
    "audience: Maintainers\n"
    "last_reviewed: 2026-12-16\n"
    "review_cadence_days: 90\n"
    "owner: CameronImmesoete\n"
    "---\n\n"
    "# Sample Doc\n\n"
    "Clean technical prose without forbidden punctuation or filler.\n"
)

VALID_SHA256 = "sha256:" + ("a" * 64)

VALID_UV_LOCK = (
    "version = 1\n"
    "revision = 2\n"
    'requires-python = ">=3.11"\n\n'
    "[[package]]\n"
    'name = "pricing-calculators"\n'
    'version = "0.1.0"\n'
    'source = { editable = "." }\n'
    'dependencies = [{ name = "numpy" }]\n\n'
    "[[package]]\n"
    'name = "numpy"\n'
    'version = "2.2.0"\n'
    'source = { registry = "https://pypi.org/simple" }\n'
    "sdist = { "
    'url = "https://files.pythonhosted.org/packages/example/numpy-2.2.0.tar.gz", '
    f'hash = "{VALID_SHA256}", '
    "size = 123456 }\n"
    "wheels = [\n"
    "    { "
    'url = "https://files.pythonhosted.org/packages/example/numpy-2.2.0-py3-none-any.whl", '
    f'hash = "{VALID_SHA256}", '
    "size = 654321 },\n"
    "]\n"
)


def _join(*parts: str) -> str:
    return "".join(parts)


def _build_compliant_repo(root: Path) -> None:
    """Create a minimal compliant repository fixture in ``root``."""
    for rel in check_repo_policy.REQUIRED_GOVERNANCE_FILES:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel.startswith("docs/") and rel.endswith(".md"):
            target.write_text(VALID_FRONTMATTER, encoding="utf-8")
        elif rel.endswith(".md"):
            target.write_text("# Clean Document\n\nDirect technical summary.\n", encoding="utf-8")
        else:
            target.write_text("# config\n", encoding="utf-8")

    for calc in check_repo_policy.REQUIRED_CALCULATORS:
        (root / calc).write_text('"""Standalone calculator stub."""\n', encoding="utf-8")

    (root / "uv.lock").write_text(VALID_UV_LOCK, encoding="utf-8")


# ---------------------------------------------------------------------------
# Baseline Pass Proof
# ---------------------------------------------------------------------------


def test_compliant_fixture_passes_both_gates(tmp_path: Path) -> None:
    _build_compliant_repo(tmp_path)
    assert check_repo_policy.check_repo_policy(tmp_path) == []
    assert check_public_leaks.check_public_leaks(tmp_path) == []
    assert check_repo_policy.main(["--root", str(tmp_path)]) == 0
    assert check_public_leaks.main(["--root", str(tmp_path)]) == 0


# ---------------------------------------------------------------------------
# Policy Gate Mutation / False-Green Tests
# ---------------------------------------------------------------------------


def test_policy_gate_rejects_injected_license_file(tmp_path: Path) -> None:
    _build_compliant_repo(tmp_path)
    (tmp_path / "LICENSE").write_text("MIT\n", encoding="utf-8")
    findings = check_repo_policy.check_repo_policy(tmp_path)
    assert any("LICENSE" in f for f in findings)
    assert check_repo_policy.main(["--root", str(tmp_path)]) == 1


def test_policy_gate_rejects_injected_github_workflow(tmp_path: Path) -> None:
    _build_compliant_repo(tmp_path)
    wf = tmp_path / ".github" / "workflows" / "ci.yml"
    wf.parent.mkdir(parents=True, exist_ok=True)
    wf.write_text("name: CI\n", encoding="utf-8")
    findings = check_repo_policy.check_repo_policy(tmp_path)
    assert any(".github/workflows" in f for f in findings)


def test_policy_gate_rejects_em_dash_en_dash_spaced_hyphen_bang_and_filler(
    tmp_path: Path,
) -> None:
    _build_compliant_repo(tmp_path)

    # Em dash
    (tmp_path / "README.md").write_text("Title\n\nWord \u2014 word.\n", encoding="utf-8")
    assert any("em dash" in f for f in check_repo_policy.check_repo_policy(tmp_path))

    # En dash
    (tmp_path / "README.md").write_text("Title\n\nPages 1\u20135.\n", encoding="utf-8")
    assert any("en dash" in f for f in check_repo_policy.check_repo_policy(tmp_path))

    # Spaced -- in prose fails, while CLI flag `--no_plot` in inline code passes.
    (tmp_path / "README.md").write_text("Run `--no_plot` cleanly.\n", encoding="utf-8")
    assert check_repo_policy.check_repo_policy(tmp_path) == []

    (tmp_path / "README.md").write_text("Bad -- dash in prose.\n", encoding="utf-8")
    assert any("spaced '--'" in f for f in check_repo_policy.check_repo_policy(tmp_path))

    # Exclamation mark in prose fails, while `!=` inside code fence passes.
    (tmp_path / "README.md").write_text("```python\nx != y\n```\n", encoding="utf-8")
    assert check_repo_policy.check_repo_policy(tmp_path) == []

    (tmp_path / "README.md").write_text("Exciting news!\n", encoding="utf-8")
    assert any("exclamation" in f for f in check_repo_policy.check_repo_policy(tmp_path))

    # Banned filler word
    (tmp_path / "README.md").write_text("We delve into pricing.\n", encoding="utf-8")
    assert any("banned filler" in f for f in check_repo_policy.check_repo_policy(tmp_path))


def test_policy_gate_enforces_docs_frontmatter_and_required_files(tmp_path: Path) -> None:
    _build_compliant_repo(tmp_path)

    # Missing frontmatter block
    (tmp_path / "docs" / "STATE.md").write_text("# No Frontmatter\n", encoding="utf-8")
    assert any("frontmatter" in f for f in check_repo_policy.check_repo_policy(tmp_path))

    # Invalid owner and date
    bad_fm = (
        "---\n"
        "title: Bad\n"
        "audience: Team\n"
        "last_reviewed: 12-16-2026\n"
        "review_cadence_days: -5\n"
        "owner: SomeoneElse\n"
        "---\n\nBody.\n"
    )
    (tmp_path / "docs" / "STATE.md").write_text(bad_fm, encoding="utf-8")
    findings = check_repo_policy.check_repo_policy(tmp_path)
    assert any("last_reviewed" in f for f in findings)
    assert any("review_cadence_days" in f for f in findings)
    assert any("owner" in f for f in findings)

    # Missing required governance file
    (tmp_path / "docs" / "STATE.md").write_text(VALID_FRONTMATTER, encoding="utf-8")
    (tmp_path / ".github" / "CODEOWNERS").unlink()
    assert any("CODEOWNERS" in f for f in check_repo_policy.check_repo_policy(tmp_path))


# ---------------------------------------------------------------------------
# Public-Leak Gate Mutation / False-Green Tests
# ---------------------------------------------------------------------------


def test_leak_gate_rejects_secrets_and_private_keys(tmp_path: Path) -> None:
    _build_compliant_repo(tmp_path)

    # Synthetic GitHub token
    gh_token = _join("ghp_", "A1b2C3d4E5", "F6g7H8i9J0", "K1l2M3n4")
    (tmp_path / "sample.py").write_text(f'TOKEN = "{gh_token}"\n', encoding="utf-8")
    assert any("secret" in f for f in check_public_leaks.check_public_leaks(tmp_path))
    assert check_public_leaks.main(["--root", str(tmp_path)]) == 1

    # Synthetic AWS key
    aws_key = _join("AK", "IA", "IOSFODNN7EXAMPLE")
    (tmp_path / "sample.py").write_text(f'KEY = "{aws_key}"\n', encoding="utf-8")
    assert any("AWS access key" in f for f in check_public_leaks.check_public_leaks(tmp_path))

    # Synthetic PEM header
    pem = _join("-----BEGIN ", "RSA ", "PRIVATE ", "KEY-----")
    (tmp_path / "sample.py").write_text(pem + "\n", encoding="utf-8")
    assert any("PEM private key" in f for f in check_public_leaks.check_public_leaks(tmp_path))


def test_leak_gate_supports_optional_local_denylist_and_internal_tlds(tmp_path: Path) -> None:
    _build_compliant_repo(tmp_path)

    # Referencing the dotfile .leak-denylist.local in .gitignore must not trigger .local TLD check.
    (tmp_path / ".gitignore").write_text(".leak-denylist.local\n", encoding="utf-8")
    assert check_public_leaks.check_public_leaks(tmp_path) == []

    # Optional gitignored .leak-denylist.local matches synthetic fixture tokens, ignoring comments.
    (tmp_path / ".leak-denylist.local").write_text(
        "# local private rules\n\nacme-private-term\n",
        encoding="utf-8",
    )
    assert check_public_leaks.check_public_leaks(tmp_path) == []

    (tmp_path / "README.md").write_text(
        "Notes referencing acme-private-term.\n", encoding="utf-8"
    )
    findings = check_public_leaks.check_public_leaks(tmp_path)
    assert any("local denylist" in f for f in findings)
    assert not any(".leak-denylist.local" in f for f in findings)

    # Generic internal TLDs (.internal, .local, .corp) are rejected.
    (tmp_path / ".leak-denylist.local").unlink()
    internal_hosts = (
        _join("api.service", ".internal"),
        _join("db.staging", ".local"),
        _join("portal.widget", ".corp"),
    )
    for internal_host in internal_hosts:
        (tmp_path / "README.md").write_text(f"Endpoint: {internal_host}\n", encoding="utf-8")
        assert any(
            "internal hostname" in f for f in check_public_leaks.check_public_leaks(tmp_path)
        ), f"Expected failure for {internal_host}"


def test_leak_gate_rejects_os_paths_and_unexpected_emails(tmp_path: Path) -> None:
    _build_compliant_repo(tmp_path)

    win_path = _join("C:\\", "Use", "rs\\", "alice\\project")
    (tmp_path / "README.md").write_text(f"Path: {win_path}\n", encoding="utf-8")
    assert any("OS user path" in f for f in check_public_leaks.check_public_leaks(tmp_path))

    mac_path = _join("/Use", "rs/", "alice/repo")
    (tmp_path / "README.md").write_text(f"Path: {mac_path}\n", encoding="utf-8")
    assert any("OS user path" in f for f in check_public_leaks.check_public_leaks(tmp_path))

    # Unexpected private email fails, while allowed immesoete.cam passes.
    allowed_email = _join("contact@", "immesoete.cam")
    (tmp_path / "README.md").write_text(f"Contact: {allowed_email}\n", encoding="utf-8")
    assert check_public_leaks.check_public_leaks(tmp_path) == []

    bad_email = _join("private.user@", "personal-mail.org")
    (tmp_path / "README.md").write_text(f"Contact: {bad_email}\n", encoding="utf-8")
    assert any("email domain" in f for f in check_public_leaks.check_public_leaks(tmp_path))


def test_leak_gate_rejects_uv_lock_provenance_and_integrity_bypasses(tmp_path: Path) -> None:
    _build_compliant_repo(tmp_path)

    good_sdist = (
        "sdist = { url = 'https://files.pythonhosted.org/a.tar.gz', "
        f"hash = '{VALID_SHA256}', size = 10 }}\n"
    )
    bypass_locks: list[tuple[str, str]] = [
        ("invalid TOML", "[[package]\nname = 'broken'\n"),
        ("empty packages", "version = 1\n"),
        (
            "non-PyPI registry",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'https://private-mirror.example.org/simple' }\n"
            + good_sdist,
        ),
        (
            "prefix-spoofed host",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'https://pypi.org.evil.example/simple' }\n"
            + good_sdist,
        ),
        (
            "userinfo-spoofed host",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            f"source = {{ registry = '{_join('https://pypi.org', '@', 'evil.example/simple')}' }}\n"
            + good_sdist,
        ),
        (
            "insecure http scheme",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'http://pypi.org/simple' }\n"
            + good_sdist,
        ),
        (
            "non-root editable source",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { editable = '.' }\n",
        ),
        (
            "root editable path escape",
            "version = 1\n[[package]]\nname = 'pricing-calculators'\n"
            "source = { editable = '../escape' }\n",
        ),
        (
            "forbidden path source",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { path = '../local_numpy' }\n",
        ),
        (
            "forbidden directory source",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { directory = '../local_numpy' }\n",
        ),
        (
            "forbidden git source",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { git = 'https://github.com/org/repo.git' }\n",
        ),
        (
            "forbidden url source",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { url = 'https://files.pythonhosted.org/a.whl' }\n",
        ),
        (
            "forbidden index source",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { index = 'https://pypi.org/simple' }\n",
        ),
        (
            "forbidden file scheme",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'file:///etc/simple' }\n"
            + good_sdist,
        ),
        (
            "forbidden ssh scheme",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            f"source = {{ registry = '{_join('ssh://git', '@', 'example.org/simple')}' }}\n"
            + good_sdist,
        ),
        (
            "missing sdist hash",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'https://pypi.org/simple' }\n"
            "sdist = { url = 'https://files.pythonhosted.org/a.tar.gz', size = 10 }\n",
        ),
        (
            "malformed sdist hash",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'https://pypi.org/simple' }\n"
            "sdist = { url = 'https://files.pythonhosted.org/a.tar.gz', "
            "hash = 'sha256:nothex', size = 10 }\n",
        ),
        (
            "zero sdist size",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'https://pypi.org/simple' }\n"
            "sdist = { url = 'https://files.pythonhosted.org/a.tar.gz', "
            f"hash = '{VALID_SHA256}', size = 0 }}\n",
        ),
        (
            "boolean sdist size",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'https://pypi.org/simple' }\n"
            "sdist = { url = 'https://files.pythonhosted.org/a.tar.gz', "
            f"hash = '{VALID_SHA256}', size = true }}\n",
        ),
        (
            "wheel with non-PyPI url",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'https://pypi.org/simple' }\n"
            "wheels = [{ url = 'https://evil.example/a.whl', "
            f"hash = '{VALID_SHA256}', size = 10 }}]\n",
        ),
        (
            "registry package without sdist or wheels",
            "version = 1\n[[package]]\nname = 'numpy'\n"
            "source = { registry = 'https://pypi.org/simple' }\n",
        ),
        (
            "inline dependency with non-PyPI source",
            "version = 1\n[[package]]\nname = 'pricing-calculators'\n"
            "source = { editable = '.' }\n"
            "dependencies = [{ name = 'numpy', "
            "source = { registry = 'https://evil.example/simple' } }]\n",
        ),
    ]

    for label, lock_content in bypass_locks:
        (tmp_path / "uv.lock").write_text(lock_content, encoding="utf-8")
        findings = check_public_leaks.check_public_leaks(tmp_path)
        assert findings, f"Expected uv.lock provenance failure for: {label}"

    (tmp_path / "uv.lock").unlink()
    findings_missing = check_public_leaks.check_public_leaks(tmp_path)
    assert any("missing" in f for f in findings_missing)


def test_check_all_smoke_rejects_stray_png(tmp_path: Path) -> None:
    """Verify Gate 4 in check_all.py fails if a stray PNG exists in root."""
    for calc in check_all.CALCULATORS:
        (tmp_path / calc).write_text("print('Metric: 1')\n", encoding="utf-8")

    assert check_all._run_cli_smoke(tmp_path) is True

    (tmp_path / "Stray_Graph.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    assert check_all._run_cli_smoke(tmp_path) is False

