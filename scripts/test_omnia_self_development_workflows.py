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


def test_self_development_reviewer_is_limited_and_auditor_can_publish_findings():
    review = read_workflow("self-development-review.yml")
    assert "permissions:\n  contents: read\n  issues: write" in review
    assert "persist-credentials: false" in review

    audit = read_workflow("self-development-audit.yml")
    assert "contents: read" in audit
    assert "pull-requests: write" in audit
    assert "issues: write" in audit
    assert "persist-credentials: false" in audit


def test_code_agent_checkout_does_not_persist_write_token():
    agent = read_workflow("self-development-code-agent.yml")
    assert "persist-credentials: false" in agent
    assert "contents: write" in agent
    assert "pull-requests: write" in agent
    assert "issues: write" in agent


def test_independent_audit_is_offline_and_has_no_paid_api_prerequisites():
    audit = read_workflow("self-development-audit.yml")
    assert "OPENAI_API_KEY" not in audit
    assert "OMNIA_SELFDEV_MODEL" not in audit
    assert "core/omnia-offline-audit-" in audit
    assert "core/omnia-audit-pagination-" not in audit
    assert "\\n" not in audit
