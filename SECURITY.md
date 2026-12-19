# Security Policy

## Supported Versions

Security updates and dependency patches are maintained on the active minor release line:

| Version | Supported |
| --- | --- |
| `>= 0.8.x` | :white_check_mark: |
| `< 0.8.0` | :x: |

## Reporting a Vulnerability

Do **not** open a public issue, pull request, or discussion for suspected security vulnerabilities.

Please report vulnerabilities privately through GitHub Private Vulnerability Reporting:

- **Advisories:** <https://github.com/lis-r-barreto/ml-system-fti-pipelines/security/advisories/new>

Include a concise description, reproduction steps or proof-of-concept, affected component(s) (`shared`, `feature`, `training`, `inference`, containers, or CI workflows), and potential impact.

### Response Timeline

- **Initial acknowledgment:** within 48 hours
- **Triage & severity assessment:** within 5 business days
- **Remediation updates:** tracked privately until a patched release is available and disclosed

## Defense-in-Depth CI/CD Security Controls

This repository enforces automated security and supply-chain gates across three phases:

- **Phase 1 — Hygiene & Governance:**
  - Conventional Branches 1.0.0 and Conventional Commits 1.0.0 (`fti-gitflow`)
  - Secret scanning with Gitleaks
  - Dependency vulnerability scanning with OSV-Scanner (blocking via `.osv-scanner.toml`)
  - GitHub Actions workflow hardening (`permissions: {}`, full 40-char SHA pinning, `persist-credentials: false`, `timeout-minutes`) audited by `actionlint` and `zizmor`
- **Phase 2 — Container, ML Artifact & Runtime API Gates:**
  - Python SAST via Ruff `S` security rules and Opengrep (`.opengrep/rules.yml`)
  - Container/IaC scanning via Trivy (`.trivyignore`), CycloneDX SBOM generation via Syft, and secondary CVE evaluation via Grype
  - ML artifact security scanning (ModelScan + Fickling with strict allowlisting and bounded decompression) before Model Registry promotion
  - Data drift validation (Pandera + Evidently AI) across canonical Feature Groups
  - Ephemeral FastAPI DAST baseline scan via OWASP ZAP (`.zap/rules.tsv`)
- **Phase 3 — Supply-Chain Hardening & Public Posture:**
  - Selective module verification and security orchestration via reusable workflows (`workflow_call`) and `dorny/paths-filter`
  - StepSecurity Harden-Runner egress monitoring (`egress-policy: audit`, auto-enabled when repository visibility is public)
  - Sigstore Cosign SBOM signing and verification (offline ephemeral key verification while private; keyless OIDC Fulcio/Rekor verification when public)
  - SLSA Level 3 build provenance attestations (`actions/attest-build-provenance`, auto-enabled when public)
  - Automated GitHub CodeQL (`python`, `actions`) and OpenSSF Scorecard SARIF uploads (auto-enabled when public)

## Branch Protection Policy

`main` and `develop` are protected branches with `enforce_admins` enabled, pull-request-only merges, and required status checks:

- `Governance, Lint, Typecheck, Boundaries & Tests`
- `Conventional PR Title Lint`
- `Secret Scan (Gitleaks)`

`.github/CODEOWNERS` protects workflows, security policies/rules, dependency manifests, and container definitions. `require_code_owner_reviews` is intentionally disabled while this repository has a single maintainer so admin PRs are not self-deadlocked; it should be enabled as soon as a second maintainer is added.
