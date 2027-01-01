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
- Read GitHub secrets or environment variables other than the explicitly supplied model key.
- Write source files, create commits or branches, or open pull requests.
- Merge pull requests, change production, deploy, restart services, or alter databases.
- Work on the paused camera/scanner scope or BQ-5520L device target.

All issue proposals are unapproved suggestions. Implementation remains in a separate branch and Draft PR, with CI and independent review. Human approval is required before merging or deployment.

## Next stage: controlled code-writing agent

A true code-writing cycle requires a separate execution environment with narrowly scoped repository write access, model/API credentials, task/time/token budgets, branch-only commits, automated tests, secret redaction, audit logs, and a hard stop on failed checks. It must never receive production credentials or merge/deploy permissions. This first stage intentionally does not grant those capabilities.

## Honesty about current operation

The workflow file can be committed and scheduled by GitHub, but it will not make model calls until the repository secret and model variable are configured. This chat cannot inspect or create GitHub Actions secrets on the user's behalf. A successful scheduled run and issue creation must be verified in Actions before calling the cycle operational.
