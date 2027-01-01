from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("omnia_self_development_auditor.py")
SPEC = importlib.util.spec_from_file_location("omnia_self_development_auditor", MODULE_PATH)
assert SPEC and SPEC.loader
AUDITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDITOR)


def test_detects_common_secret_formats():
    for value in (
        "sk-" + "A" * 24,
        "ghp_" + "a" * 30,
        "github_pat_" + "b" * 30,
        "AKIA1234567890ABCDEF",
        "-----BEGIN RSA PRIVATE KEY-----",
        'api_key="a-long-secret-value"',
    ):
        assert AUDITOR.contains_secret_like_value(value)


def test_does_not_flag_ordinary_code_or_short_placeholders():
    assert not AUDITOR.contains_secret_like_value(
        'api_key = os.getenv("OPENAI_API_KEY")\npassword = None'
    )


def test_audit_comment_is_advisory_and_contains_findings():
    body = AUDITOR.render_comment({
        "verdict": "findings",
        "summary": "One possible reliability issue needs human review.",
        "findings": [{
            "severity": "high",
            "file": "backend/main.py",
            "evidence": "The branch retries after an ambiguous provider response.",
            "recommendation": "Persist an explicit unknown delivery state before retrying.",
        }],
    })
    assert AUDITOR.MARKER in body
    assert "HIGH" in body
    assert "backend/main.py" in body
    assert "does not approve the PR" in body


def test_auditor_accepts_only_generated_or_staged_self_development_branches():
    assert AUDITOR.is_auditable_branch("omnia/selfdev-issue-123")
    assert AUDITOR.is_auditable_branch("core/selfdev-audit-fail-closed-20270101")
    assert not AUDITOR.is_auditable_branch("core/omnia-self-development-cycle-20270101")
    assert not AUDITOR.is_auditable_branch("feature/unrelated")
