## Agent skills

### Issue tracker

Issues for this repo live as GitHub issues. See `docs/agents/issue-tracker.md`.

### Triage labels

The five canonical triage roles map to label strings equal to their names: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: domain docs are a root `GLOSSARY.md` plus `docs/adr/`. See `docs/agents/domain.md`.

### Local verification before push

Everything that can be verified locally must pass before pushing to GitHub:

- Install and keep `pre-commit` hooks active for `pre-commit`, `commit-msg`, and `pre-push` (`uv run pre-commit install`).
- Run `ruff`, `mypy`, `lint-imports`, `pytest`, and `fti-gitflow` locally before committing/pushing.
- Test GitHub Actions workflows locally with `act` (both dry-run in `pre-push` and targeted `act` job runs when editing `.github/workflows/`) before pushing.
- Push only `feature/*` branches; `develop` and `main` are protected and promoted exclusively via Pull Request.
