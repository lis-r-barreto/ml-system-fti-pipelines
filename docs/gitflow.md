# Gitflow Branch Structure

This repository follows the [gitflow](https://github.com/nvie/gitflow) branching
model using the `git flow` extension. Every ticket in the issue tracker is
implemented on a feature branch and reaches `main` only through `develop`.

## Branches

| Branch | Role | Created from | Merges into |
| --- | --- | --- | --- |
| `main` | Production trunk. Every commit on it is a release. | — | — |
| `develop` | Integration branch. Completed features land here between releases. | `main` | `main` (via `release/*`) |
| `feature/migrate-fti-pipelines` | Long-running feature branch for the FTI migration described in `SPEC-FTI-MIGRATION.md`. | `develop` | `develop` |
| `release/<version>` | Release hardening. | `develop` | `main` and `develop` |
| `hotfix/<version>` | Urgent production fixes. | `main` | `main` and `develop` |
| `support/<version>` | Maintenance for already released versions. | `main` | — |

Flow: `feature/*` → `develop` → `main`. Nothing is committed directly to `main`
or `develop`; they only receive merges.

## gitflow configuration

The `git flow` extension keeps its settings in the clone-local git config
(`gitflow.*` keys under `.git/config`), so they cannot be committed. This
repository expects:

| Setting | Value |
| --- | --- |
| `gitflow.branch.master` | `main` |
| `gitflow.branch.develop` | `develop` |
| `gitflow.prefix.feature` | `feature/` |
| `gitflow.prefix.release` | `release/` |
| `gitflow.prefix.hotfix` | `hotfix/` |
| `gitflow.prefix.support` | `support/` |
| `gitflow.prefix.versiontag` | *(empty — tags are bare version numbers)* |

A fresh clone has no branches beyond the ones that exist on the remote and no
`gitflow.*` settings, so run the setup script once per clone:

```sh
scripts/setup-gitflow.sh
```

The script is idempotent: it sets the keys above and creates `main` and
`develop` only when they are missing.

## Everyday commands

```sh
git flow feature start <name>       # branch feature/<name> off develop
git flow feature finish <name>      # merge feature into develop, delete the branch
git flow release start <version>    # branch release/<version> off develop
git flow release finish <version>   # tag, merge into main and develop
git flow hotfix start <version>     # branch hotfix/<version> off main
git flow hotfix finish <version>    # tag, merge into main and develop
```

## Verifying the setup

```sh
git flow version
git config --get-regexp '^gitflow\.'
git branch -a
```
