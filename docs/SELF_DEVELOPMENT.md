# OMNIA Self-Development Review

## Purpose

This is the first, deliberately bounded stage of OMNIA's self-development capability. A weekly GitHub Actions job reviews a small, curated snapshot of project documentation and tracked-file inventory, then proposes at most one engineering task as a GitHub issue.

It is an automated reviewer and backlog planner, not yet an autonomous code-writing agent.

## Activation

Configure these values in the repository's GitHub settings:

- Actions secret `OPENAI_API_KEY`: an API key for the OpenAI API. The workflow sends the bounded project snapshot to the OpenAI Responses API using this key.
- Actions repository variable `OMNIA_SELFDEV_MODEL`: an API model identifier enabled for that key.

Then enable GitHub Actions for the repository. The workflow runs weekly (Monday 03:17 UTC) and can also be started manually from Actions.

If either setting is absent, the job exits safely without making an API request or creating an issue. No credentials are committed to the repository.

## Permissions and safeguards

The workflow token has only `contents: read` and `issues: write` permissions.

The agent may:
- Read the selected project documentation and tracked-file inventory.
- Suggest one narrow, testable engineering task.
- Create one labelled issue, unless an equivalent open issue already exists.

The agent may not:
- Access any repository secret other than the explicitly provided `OPENAI_API_KEY` and narrowly scoped `GH_TOKEN` required for GitHub issue operations.
- Write source files, create commits or branches, or open pull requests.
- Invoke merge, deployment, service-restart, or database-mutation operations. The workflow token still has repository write scopes needed to push a feature branch and open a Draft PR; therefore `main` must require human approval and must not allow the Actions token to bypass branch protection.
- Work on the paused camera/scanner scope or BQ-5520L device target.

All issue proposals are unapproved suggestions. Implementation remains in a separate branch and Draft PR, with CI and independent review. Human approval is required before merging or deployment.

## Stage 2: issue-approved code-writing agent

The second workflow, `.github/workflows/self-development-code-agent.yml`, implements a constrained code-writing cycle. During the initial staged rollout the code-writing job is explicitly disabled. It cannot run by label or manual dispatch until the Docker-isolated runner hardening is merged and verified. The hardened stage then enables automatic label-triggered execution, with the agent re-checking the open issue and `omnia-selfdev-approved` label through the GitHub API.

The agent receives only the selected issue, a bounded snapshot of tracked Python/Markdown source, the OpenAI API key, and a GitHub Actions token scoped by the workflow. It may propose a patch only under `backend/*.py`, `scripts/*.py`, and `docs/*.md`. It rejects workflow/configuration paths, path traversal, new/deleted/binary files, oversized patches, and camera/scanner or BQ-5520L tasks. It does not receive production credentials.

Before opening a Draft PR it must pass:
- Patch allowlist and size validation.
- `git apply --check`.
- Python compilation for changed Python files.
- `pytest -q backend/test_main.py`.

It creates a new issue-specific branch and Draft PR, then comments on the issue. Existing branches are never overwritten. Failed checks stop the run before commit/PR creation. The generated code remains untrusted and requires full independent review and CI. The agent has no merge, deployment, database, or production permissions.

The approval label is a human gate for each individual task. The reviewer workflow creates both the proposal and approval labels only after all reviewer prerequisites are configured. The reviewer can be started manually or runs on its weekly schedule. In this first rollout stage, code generation is disabled. The Docker-isolated runner stage restores automatic label-triggered code generation after its own CI has passed. OMNIA may research and propose work independently, but each code-writing task must be explicitly approved.

## Independent audit of generated PRs

The `.github/workflows/self-development-audit.yml` workflow runs for same-repository PRs from generated `omnia/selfdev-*` branches and staged framework `core/selfdev-*` branches. It checks out the PR's trusted base branch, not the proposed head code, then reads the PR diff through the GitHub API without executing the proposed code. The framework/bootstrap PRs that introduce or materially change the auditor (including PRs #479 and #505) are deliberately outside this branch filter: the workflow checks out the trusted base branch, so the new auditor is not present there until the PR is integrated. These bootstrap PRs require separate human review and CI; later generated PRs can be audited by the trusted, integrated auditor. Before local rule-based analysis it checks for common credential formats and enforces a strict size limit. The current auditor is fully offline and does not call a model API. Suspected secrets or oversized diffs are not analysed; the workflow posts a warning instead.

The auditor posts or updates one advisory PR comment with a verdict and findings. It cannot approve, request changes, merge, or deploy. The comment is not a substitute for full CI, human review, or secret scanning.

## Honesty about current operation

The workflow file can be committed and scheduled by GitHub, but it will not make model calls until the repository secret and model variable are configured. This chat cannot inspect or create GitHub Actions secrets on the user's behalf. A successful scheduled run and issue creation must be verified in Actions before calling the cycle operational.
