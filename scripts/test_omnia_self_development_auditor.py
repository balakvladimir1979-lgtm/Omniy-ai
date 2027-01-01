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


def test_missing_audit_configuration_lists_every_missing_value():
    assert AUDITOR.missing_audit_configuration("", "", "", "", 0) == [
        "GITHUB_REPOSITORY",
        "GH_TOKEN",
        "OPENAI_API_KEY",
        "OMNIA_SELFDEV_MODEL",
        "PR_NUMBER",
    ]


def test_complete_audit_configuration_is_accepted():
    assert AUDITOR.missing_audit_configuration(
        "owner/repo", "github-token", "openai-key", "configured-model", 12
    ) == []


def test_audit_configuration_rejects_boolean_and_nonpositive_pr_numbers():
    for number in (True, False, 0, -1):
        assert "PR_NUMBER" in AUDITOR.missing_audit_configuration(
            "owner/repo", "github-token", "openai-key", "configured-model", number
        )


def test_rejects_missing_changed_file_patch():
    try:
        AUDITOR.validate_complete_file_patches([
            {"filename": "backend/main.py", "patch": "@@ -1 +1 @@\\n-old\\n+new"}
        ])
    except RuntimeError:
        raise AssertionError("valid patch unexpectedly rejected")
    try:
        AUDITOR.validate_complete_file_patches([
            {"filename": "backend/large.py", "patch": None}
        ])
    except RuntimeError as error:
        assert "large.py" in str(error)
    else:
        raise AssertionError("missing patch was accepted")


def test_rejects_file_listing_at_pagination_boundary():
    try:
        AUDITOR.validate_complete_file_patches([
            {"filename": f"backend/file_{index}.py", "patch": "@@ -1 +1 @@\\n-old\\n+new"}
            for index in range(100)
        ])
    except RuntimeError as error:
        assert "pagination" in str(error)
    else:
        raise AssertionError("100-file response was treated as complete")


def test_main_returns_failure_before_network_when_unconfigured(monkeypatch):
    monkeypatch.setattr(AUDITOR.os, "environ", {})
    monkeypatch.setattr(
        AUDITOR,
        "fetch_pr_diff",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("GitHub API must not be called")),
    )
    assert AUDITOR.main() == 2


def test_auditor_accepts_only_generated_or_staged_self_development_branches():
    assert AUDITOR.is_auditable_branch("omnia/selfdev-issue-123")
    assert AUDITOR.is_auditable_branch("core/selfdev-audit-fail-closed-20270101")
    assert not AUDITOR.is_auditable_branch("core/omnia-self-development-cycle-20270101")
    assert not AUDITOR.is_auditable_branch("feature/unrelated")


def test_only_clean_no_findings_verdict_passes_audit_gate():
    assert AUDITOR.is_clean_audit({
        "verdict": "no_blocking_findings",
        "summary": "No blocking issue was established.",
        "findings": [],
    })
    assert not AUDITOR.is_clean_audit({
        "verdict": "findings",
        "summary": "One issue found.",
        "findings": [{"severity": "high"}],
    })
    assert not AUDITOR.is_clean_audit({
        "verdict": "insufficient_context",
        "summary": "Diff cannot be assessed.",
        "findings": [],
    })
    assert not AUDITOR.is_clean_audit({
        "verdict": "no_blocking_findings",
        "summary": "Inconsistent result.",
        "findings": [{"severity": "low"}],
    })


def test_clean_audit_requires_summary_and_explicit_empty_findings():
    assert not AUDITOR.is_clean_audit({"verdict": "no_blocking_findings"})
    assert not AUDITOR.is_clean_audit({
        "verdict": "no_blocking_findings",
        "summary": "No issues.",
    })
    assert not AUDITOR.is_clean_audit({
        "verdict": "no_blocking_findings",
        "summary": "No issues.",
        "findings": None,
    })
    assert not AUDITOR.is_clean_audit({
        "verdict": "no_blocking_findings",
        "summary": "   ",
        "findings": [],
    })
