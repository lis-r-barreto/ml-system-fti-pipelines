#!/usr/bin/env bash
# Pre-merge verification gate for merging feature/migrate-fti-pipelines -> develop.
# Ensures gitflow configuration, branch structure, typechecking, and full test suite pass.
set -eu

repo_root=$(git rev-parse --show-toplevel 2>/dev/null) || {
  echo "error: not inside a git repository" >&2
  exit 1
}
cd "$repo_root"

required_branches=("main" "develop" "feature/migrate-fti-pipelines")
for branch in "${required_branches[@]}"; do
  if ! git rev-parse --verify --quiet "refs/heads/$branch" >/dev/null; then
    echo "error: missing required gitflow branch '$branch' (run scripts/setup-gitflow.sh)" >&2
    exit 1
  fi
done

if [ "$(git config --get gitflow.branch.master || true)" != "main" ] ||
   [ "$(git config --get gitflow.branch.develop || true)" != "develop" ]; then
  echo "error: gitflow branch config missing (run scripts/setup-gitflow.sh)" >&2
  exit 1
fi

if ! git diff --quiet || ! git diff --cached --quiet; then
  echo "error: working tree has uncommitted tracked changes; commit or stash before merging" >&2
  exit 1
fi

echo "Running mypy typecheck..."
mypy src tests

echo "Running full pytest suite..."
pytest

echo "All pre-merge checks passed."
echo "Ready to merge feature/migrate-fti-pipelines -> develop via:"
echo "  git checkout develop && git merge --no-ff feature/migrate-fti-pipelines"
