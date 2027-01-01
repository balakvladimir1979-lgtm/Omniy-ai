# OMNIA Self-Development Review

## Purpose

This is the first, deliberately bounded stage of OMNIA's self-development capability. A weekly GitHub Actions job reviews a small, curated snapshot of project documentation and tracked-file inventory, then proposes at most one engineering task as a GitHub issue.

It is an automated reviewer and backlog planner, not yet an autonomous code-writing agent.

## Activation

Configure these values in the repository's GitHub settings:

- Actions secret `OPENAI_API_KEY`: an API key for the OpenAI API. The workflow sends the bounded project snapshot to the OpenAI Responses API using this key.
- Actions repository variable `OMNIA_SELFDEV_MODEL`: an API model identifier enabled for that key.

Then enable GitHub Actions for the repository. The workflow runs weekly (Monday 03:17 UTC) and can also be started manually from Actions.

If either setting is absent, the reviewer exits with a non-zero status before making an API request, creating labels, or creating an issue. Missing configuration is not reported as a successful review. No credentials are committed to the repository.

## Permissions and safeguards

The workflow token has only `contents: read` and `issues: write` permissions.

The agent may:
- Read the selected project documentation and tracked-file inventory.
- Suggest one narrow, testable engineering task.
- Create one labelled issue, unless an equivalent open issue already exists.

The agent may not:
- Access any repository secret other than the explicitly provided `OPENAI_API_KEY` and narrowly scoped `GH_TOKEN` required for GitHub issue and pull-request operations.
- Write source files, create commits or branches, or open pull requests.
- Merge pull requests, change production, deploy, restart services, or alter databases.
- Work on the paused camera/scanner scope or BQ-5520L device target.

All issue proposals are unapproved suggestions. Implementation remains in a separate branch and Draft PR, with CI and independent review. Human approval is required before merging or deployment.

## Stage 2: issue-approved code-writing agent

The second workflow, `.github/workflows/self-development-code-agent.yml`, implements a constrained code-writing cycle. It starts only when the repository owner adds the `omnia-selfdev-approved` label to an open issue, or the repository owner manually dispatches it with an issue number. The agent independently re-checks the label and issue state through the GitHub API. The reviewer creates the label definitions but never applies the approval label.

The agent receives the selected issue, a bounded snapshot of tracked Python/Markdown source, the OpenAI API key, the GitHub Actions token, and a separate read-only branch-protection token. Before sending the issue or source snapshot to OpenAI, it scans for common secret formats and refuses to submit the context if a likely credential is found. It may propose a patch only under `backend/*.py`, `scripts/*.py`, and `docs/*.md`. It rejects workflow/configuration paths, migrations, deployment and infrastructure paths, test files, path traversal, new/deleted/binary files, oversized patches, and camera/scanner or BQ-5520L tasks. It does not receive production credentials.

Before opening a Draft PR it must pass:
- Patch allowlist and size validation; the agent, all `omnia_self_development_*` safety modules, and every existing test file (`test_*.py` / `*_test.py`) are protected from modification. Human maintainers must add or revise tests separately.
- `git apply --check`.
- Python compilation for changed Python files.
- The complete backend test suite, executed in a disposable Docker container.

The test image contains the tracked application source needed by the complete backend suite (including frontend assets and the root Dockerfile), while excluding Git metadata, environment files, and private-key/certificate files. It installs the repository's declared backend dependency ranges during image build. These are bounded version ranges, not a hash-locked dependency set, so exact package versions may change between builds. The test container then runs as an unprivileged UID, with networking disabled, a read-only root filesystem, no Linux capabilities, no-new-privileges, bounded CPU/memory/processes, and only temporary writable filesystems. It receives no GitHub token, OpenAI key, repository credentials, or production secrets. The CI pipeline explicitly exercises this Docker runner, and Docker must be available on the GitHub Actions runner. The image build does not execute the proposed source code; the source is only copied into the image, and test execution occurs later in the restricted container.

This is a meaningful OS/container isolation boundary, not a formal proof against every kernel/container escape or malicious dependency. Dependency installation occurs in the image-build stage and relies on the repository's trusted requirements file; the generated patch cannot modify dependency files. If Docker is unavailable or the isolated suite fails, the agent stops and does not create a branch or PR.

It creates a new issue-specific branch and Draft PR, then comments on the issue. Existing branches are never overwritten. Because the PR is created with `GITHUB_TOKEN`, GitHub may place the resulting pull-request workflow runs in an approval-required state; the repository owner must approve those runs in Actions before CI and the independent audit can execute. Failed checks stop the run before commit/PR creation. The generated code remains untrusted and requires full independent review and CI. The agent code does not invoke merge, deployment, or database-mutation operations. Its workflow token does have repository write scopes needed to push a feature branch and open a Draft PR, so `main` must require human approval and must not allow the Actions token to bypass branch protection. Before any code-writing request or model call, the agent queries GitHub's branch-protection API and refuses unless `main` requires at least one pull-request approval, enforces the rule for administrators, requires strict CI status checks for `Backend checks`, `OMNIA backend tests`, `OMNIA source validation`, `OMNIA validation`, and `OMNIA Self-Development Independent Audit`, disallows force-pushes and branch deletion, and has no configured pull-request approval bypass actors. The agent uses a separate repository secret `OMNIA_BRANCH_PROTECTION_TOKEN` containing a fine-grained GitHub token restricted to this repository with **Contents: read** and **Administration: read** only. The ordinary Actions token is not used to inspect branch protection. The repository owner must additionally verify that the Actions bot is not configured as a bypass actor; the agent does not infer that from the protected flag.

The approval label is a repository-owner-only gate for each individual task: the code-writing workflow checks that the actor who added the label or manually dispatched the workflow is the repository owner. The reviewer workflow creates the proposal and approval label definitions only after all reviewer prerequisites are configured; it does not approve issues. The reviewer can be started manually or will run on its weekly schedule. Once these workflows are on the default branch, the owner can explicitly approve an open task by adding the approval label. This is intentional: OMNIA may independently research and draft changes, but each code-writing task must be explicitly approved.

## Independent audit of generated PRs

The `.github/workflows/self-development-audit.yml` workflow runs for same-repository PRs from generated `omnia/selfdev-*` branches and staged framework `core/selfdev-*` branches, but only when the PR author is the repository owner or `github-actions[bot]`. It checks out the PR's trusted base branch, not the proposed head code, then reads the PR diff through the GitHub API without executing the proposed code. Before sending the diff to the model it checks for common credential formats, verifies that GitHub supplied patch text for every changed file, rejects the 100-file pagination boundary, and enforces a strict size limit. Suspected secrets, incomplete diffs, or oversized diffs are not sent to the model; the workflow fails closed and requires human review. The initial framework PR #479 itself is outside this branch filter and requires separate human review.

The auditor posts or updates one PR comment with a verdict and findings. The audit check passes only for `no_blocking_findings` with an empty findings list; findings, insufficient context, malformed results, missing credentials, or incomplete diffs fail closed. It cannot approve, request changes, merge, or deploy. A clean model result is not a substitute for full CI, human review, or independent secret scanning.

## Honesty about current operation

The workflow file can be committed and scheduled by GitHub, but it will not make model calls until `OPENAI_API_KEY` and `OMNIA_SELFDEV_MODEL` are configured. Code-writing also requires `OMNIA_BRANCH_PROTECTION_TOKEN` with read-only Contents and Administration permissions. Never paste credentials into chat. This chat cannot inspect or create GitHub Actions secrets on the user's behalf. A successful scheduled run and issue creation must be verified in Actions before calling the cycle operational.
