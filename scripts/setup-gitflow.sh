#!/usr/bin/env bash
# Configure the git flow extension and create the branch structure this repo uses.
# gitflow settings live in .git/config, which is not version controlled, so every
# fresh clone runs this once. Safe to run repeatedly: it never moves or deletes an
# existing branch and only overwrites the gitflow.* keys with the same values.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

if ! git flow version >/dev/null 2>&1; then
  echo "error: the git flow extension is not installed (https://github.com/nvie/gitflow)" >&2
  exit 1
fi

git config gitflow.branch.master main
git config gitflow.branch.develop develop
git config gitflow.prefix.feature feature/
git config gitflow.prefix.release release/
git config gitflow.prefix.hotfix hotfix/
git config gitflow.prefix.support support/
git config gitflow.prefix.versiontag ""

branch_exists() {
  git rev-parse --verify --quiet "refs/heads/$1" >/dev/null
}

if ! branch_exists main; then
  if git rev-parse --verify --quiet refs/remotes/origin/main >/dev/null; then
    git branch main origin/main
  else
    git branch main HEAD
  fi
  echo "created branch main"
fi

if ! branch_exists develop; then
  git branch develop main
  echo "created branch develop"
fi

echo "gitflow configured: master=main develop=develop prefixes=feature/ release/ hotfix/ support/"
echo "current branch: $(git rev-parse --abbrev-ref HEAD)"
