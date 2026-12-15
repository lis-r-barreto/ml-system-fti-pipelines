#!/usr/bin/env bash
# Configure the git flow extension and create this repo's branch structure:
# main, develop, and the long-running feature/migrate-fti-pipelines branch.
#
# gitflow settings live in .git/config, which is not version controlled, so every
# fresh clone runs this once. Safe to run repeatedly: existing branches are never
# moved or deleted, and the gitflow.* keys are reset to the values below.
set -eu

repo_root=$(git rev-parse --show-toplevel 2>/dev/null) || {
  echo "error: not inside a git repository" >&2
  exit 1
}
cd "$repo_root"

if ! git flow version >/dev/null 2>&1; then
  echo "error: the git flow extension is not installed (https://github.com/nvie/gitflow)" >&2
  exit 1
fi

git config --local gitflow.branch.master main
git config --local gitflow.branch.develop develop
git config --local gitflow.prefix.feature feature/
git config --local gitflow.prefix.release release/
git config --local gitflow.prefix.hotfix hotfix/
git config --local gitflow.prefix.support support/
git config --local gitflow.prefix.versiontag ""

ref_exists() {
  git rev-parse --verify --quiet "$1" >/dev/null
}

if ! ref_exists HEAD && ! ref_exists refs/heads/main; then
  echo "error: the repository has no commits yet, nothing to branch from" >&2
  exit 1
fi

# main: prefer the remote trunk, so a fresh clone never seeds it from a feature tip.
if ! ref_exists refs/heads/main; then
  if ref_exists refs/remotes/origin/main; then
    git branch --track main origin/main
    echo "created branch main from origin/main"
  else
    git branch main HEAD
    echo "warning: created branch main from HEAD ($(git rev-parse --abbrev-ref HEAD));"
    echo "         check it points at the intended trunk commit"
  fi
fi

# develop always branches from main.
if ! ref_exists refs/heads/develop; then
  git branch develop main
  echo "created branch develop from main"
fi

# The FTI migration runs on one long-lived feature branch.
migration_branch=feature/migrate-fti-pipelines
if ! ref_exists "refs/heads/$migration_branch"; then
  if ref_exists "refs/remotes/origin/$migration_branch"; then
    git branch --track "$migration_branch" "origin/$migration_branch"
  else
    git branch "$migration_branch" develop
  fi
  echo "created branch $migration_branch"
fi

echo "gitflow configured: master=main develop=develop"
echo "current branch: $(git rev-parse --abbrev-ref HEAD)"
