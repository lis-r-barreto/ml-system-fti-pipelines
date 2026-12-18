#!/usr/bin/env bash
set -euo pipefail

HEAD_BRANCH="${1:?branch name is required}"

case "$HEAD_BRANCH" in
  develop|main)
    uv run python -m fti_pipelines.shared.governance.cli validate-branch --branch "$HEAD_BRANCH" --allow-protected
    ;;
  release/v*)
    uv run python -m fti_pipelines.shared.governance.cli validate-branch --branch "$HEAD_BRANCH" --allow-release
    ;;
  dependabot/*)
    if [[ "${ALLOW_DEPENDABOT:-false}" == "true" ]]; then
      uv run python -m fti_pipelines.shared.governance.cli validate-branch --branch "$HEAD_BRANCH" --allow-dependabot
    else
      uv run python -m fti_pipelines.shared.governance.cli validate-branch --branch "$HEAD_BRANCH"
    fi
    ;;
  *)
    uv run python -m fti_pipelines.shared.governance.cli validate-branch --branch "$HEAD_BRANCH"
    ;;
esac
