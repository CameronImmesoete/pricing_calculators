# Security Policy

## Scope

This repository provides offline, standalone Python pricing calculators intended for local CLI execution and client-side Pyodide browser execution at [https://immesoete.cam/tools/pricing/](https://immesoete.cam/tools/pricing/).

## Security Posture

- **Zero Network Calls**: Calculator modules perform purely local numerical computation and local PNG chart rendering. They make no outbound HTTP requests, collect no telemetry, and read no environment secrets.
- **Supply-Chain Provenance**: All locked dependencies in `uv.lock` resolve strictly from official PyPI hosts (`https://pypi.org/` and `https://files.pythonhosted.org/`), enforced mechanically by `scripts/check_public_leaks.py`.
- **Automated Leak Screening**: Every local verification run scans all repository files for credentials, private keys, AWS ARNs, local OS user paths, generic internal TLDs, unexpected emails, optional local denylist matches (`.leak-denylist.local`), and strict TOML-parsed `uv.lock` PyPI provenance.
- **Dependency Maintenance**: Monthly grouped minor and patch updates are configured via `.github/dependabot.yml` with major upgrades reviewed manually.

## Reporting a Vulnerability

If you discover a security issue, dependency concern, or accidental data exposure in this repository, please contact the maintainer privately through GitHub at [https://github.com/CameronImmesoete](https://github.com/CameronImmesoete) rather than opening a public issue with sensitive details.

Include:

- Affected file path or dependency name
- Minimal reproduction steps or verification command
- Impact assessment and any suggested remediation
