# Gitflow Branch Structure

This repository follows the [gitflow](https://github.com/nvie/gitflow) branching
model using the `git flow` extension. Work is done on feature branches; completed
work reaches `main` through `develop`.

## Branches

| Branch | Role | Created from | Merges into |
| --- | --- | --- | --- |
| `main` | Production trunk. Releases live here; it only receives merges. | — | — |
| `develop` | Integration branch. Completed features land here between releases. | `main` | `main` (via `release/*`) |
| `feature/migrate-fti-pipelines` | Long-running feature branch for the FTI migration. | `develop` | `develop` |
| `release/<version>` | Release hardening. | `develop` | `main` and `develop` |
| `hotfix/<version>` | Urgent production fixes. | `main` | `main` and `develop` |
| `support/<version>` | Maintenance for already released versions. | `main` | — |

Flow: `feature/*` → `develop` → `main`. `main` and `develop` only receive merges.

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

A fresh clone has only the default branch checked out locally and no `gitflow.*`
settings, so run the setup script once per clone:

```sh
scripts/setup-gitflow.sh
```

The script:

- writes the settings above with `git config --local` (any customised value is
  replaced), and
- creates `main` from `origin/main` when that exists — otherwise from `HEAD`,
  with a warning — plus `develop` from `main` and
  `feature/migrate-fti-pipelines` from `origin` or `develop`.

It never moves or deletes an existing branch, so running it twice changes
nothing. The `release/`, `hotfix/` and `support/` prefixes are the extension's
standard names, configured so those commands never fall back to a `master`-era
default.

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
git config --local --get-regexp '^gitflow\.'
git flow feature list
git branch -vv
```
