from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"


def read_workflow(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def assert_read_only_checkout(name: str) -> None:
    content = read_workflow(name)
    assert "permissions:\n  contents: read" in content, name
    checkouts = content.count("uses: actions/checkout@v4")
    persisted = content.count("persist-credentials: false")
    assert checkouts > 0, name
    assert persisted == checkouts, (name, checkouts, persisted)


def test_ci_workflows_use_read_only_tokens_and_do_not_persist_checkout_credentials():
    for name in (
        "backend-ci.yml",
        "backend-tests.yml",
        "omnia-validation.yml",
        "validate.yml",
        "android-apk.yml",
    ):
        assert_read_only_checkout(name)


def test_self_development_reviewer_and_auditor_use_read_only_repo_permissions():
    review = read_workflow("self-development-review.yml")
    assert "permissions:\n  contents: read\n  issues: write" in review
    assert "persist-credentials: false" in review

    audit = read_workflow("self-development-audit.yml")
    assert "contents: read" in audit
    assert "pull-requests: read" in audit
    assert "issues: write" in audit
    assert "persist-credentials: false" in audit


def test_code_agent_checkout_does_not_persist_write_token():
    agent = read_workflow("self-development-code-agent.yml")
    assert "persist-credentials: false" in agent
    assert "contents: write" in agent
    assert "pull-requests: write" in agent
    assert "issues: write" in agent


def test_api_key_backed_audit_is_restricted_to_owner_or_agent_prs():
    audit = read_workflow("self-development-audit.yml")
    assert "github-actions[bot]" in audit
    assert "github.repository_owner" in audit
    assert "pull_request.head.repo.full_name == github.repository" in audit


def test_code_writing_workflow_requires_repository_owner_activation():
    agent = read_workflow("self-development-code-agent.yml")
    assert "github.actor == github.repository_owner" in agent
    assert "github.event.label.name == 'omnia-selfdev-approved'" in agent
    assert "OMNIA_BRANCH_PROTECTION_TOKEN: ${{ secrets.OMNIA_BRANCH_PROTECTION_TOKEN }}" in agent
    assert "administration: read" not in agent


def test_independent_audit_reports_all_missing_prerequisites():
    audit = read_workflow("self-development-audit.yml")
    assert 'missing=()' in audit
    assert 'missing+=("OPENAI_API_KEY")' in audit
    assert 'missing+=("OMNIA_SELFDEV_MODEL")' in audit
    assert 'Missing audit configuration:' in audit
