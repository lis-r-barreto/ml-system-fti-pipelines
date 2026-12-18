"use strict";

const { execFileSync } = require("node:child_process");

/**
 * Resolve a SemVer tag from main HEAD and idempotently create the git tag + GitHub Release.
 */
async function tagMainRelease({ github, core, context }) {
  const { owner, repo } = context.repo;
  const releaseTag = execFileSync(
    "uv",
    [
      "run",
      "python",
      "-m",
      "fti_pipelines.shared.governance.cli",
      "resolve-release-tag",
      "--commit-ref",
      "HEAD",
    ],
    { encoding: "utf8" },
  ).trim();

  if (!releaseTag) {
    core.info("No release version found on main HEAD; skipping tag creation.");
    return;
  }

  let tagExists = false;
  try {
    const { data: existingRef } = await github.rest.git.getRef({
      owner,
      repo,
      ref: `tags/${releaseTag}`,
    });
    tagExists = true;
    let existingSha = existingRef.object.sha;
    if (existingRef.object.type === "tag") {
      const { data: tagObj } = await github.rest.git.getTag({
        owner,
        repo,
        tag_sha: existingRef.object.sha,
      });
      existingSha = tagObj.object.sha;
    }
    if (existingSha !== context.sha) {
      throw new Error(
        `Release tag ${releaseTag} already exists at ${existingSha} (expected ${context.sha}); refusing to duplicate or overwrite tag.`,
      );
    }
    core.info(`Release tag ${releaseTag} already exists at ${context.sha}.`);
  } catch (err) {
    if (err.status !== 404) {
      throw err;
    }
  }

  if (!tagExists) {
    await github.rest.git.createRef({
      owner,
      repo,
      ref: `refs/tags/${releaseTag}`,
      sha: context.sha,
    });
    core.info(`Created release tag ${releaseTag} at ${context.sha}.`);
  }

  try {
    await github.rest.repos.getReleaseByTag({
      owner,
      repo,
      tag: releaseTag,
    });
    core.info(`GitHub Release ${releaseTag} already exists.`);
    return;
  } catch (err) {
    if (err.status !== 404) {
      throw err;
    }
  }

  await github.rest.repos.createRelease({
    owner,
    repo,
    tag_name: releaseTag,
    target_commitish: context.sha,
    name: `Release ${releaseTag}`,
    generate_release_notes: true,
  });
  core.info(`Created GitHub Release ${releaseTag}.`);
}

module.exports = { tagMainRelease };
