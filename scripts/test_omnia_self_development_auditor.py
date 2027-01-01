from __future__ import annotations

import importlib.util
import io
import urllib.error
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
        'api_key = os.getenv("OPENAI_API_KEY")\\npassword = None'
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
    assert AUDITOR.is_auditable_branch("core/omnia-self-development-cycle-20270101")
    assert AUDITOR.is_auditable_branch("core/omnia-offline-audit-20270101")
    assert AUDITOR.is_auditable_branch("core/omnia-audit-pagination-completeness-20270101")
    assert not AUDITOR.is_auditable_branch("feature/unrelated")


def test_http_error_diagnostics_include_provider_code_and_redact_credentials():
    headers = {"x-request-id": "req_test_123", "retry-after": "2"}
    fake_token = "sk-" + "abcdefghijklmnopqrstuv"
    body = (
        '{"error":{"type":"rate_limit_error","code":"rate_limit_exceeded",'
        '"message":"Slow down; token ' + fake_token + ' must not leak"}}'
    ).encode("utf-8")
    error = urllib.error.HTTPError(
        "https://api.github.com/repos/example/repo/pulls/1", 429, "Too Many Requests", headers, io.BytesIO(body)
    )

    message = AUDITOR.describe_http_error(error)

    assert "HTTP 429" in message
    assert "rate_limit_error" in message
    assert "rate_limit_exceeded" in message
    assert "req_test_123" in message
    assert "retry-after=2" in message
    assert fake_token not in message
    assert "[REDACTED]" in message


def test_http_error_diagnostics_handle_non_json_body():
    error = urllib.error.HTTPError(
        "https://api.github.com/repos/example/repo/pulls/1", 503, "Unavailable", {}, io.BytesIO(b"not-json")
    )
    message = AUDITOR.describe_http_error(error)
    assert "GitHub API HTTP 503" in message
    assert "reason=Unavailable" in message
    assert "body=not-json" in message


def test_http_error_diagnostics_report_gateway_message_without_leaking_secrets():
    body = b'{"message":"Resource not accessible by integration","status":"403"}'
    error = urllib.error.HTTPError(
        "https://api.github.com/repos/example/repo/issues/1/comments",
        403,
        "Forbidden",
        {"content-type": "application/json", "server": "github.com"},
        io.BytesIO(body),
    )

    message = AUDITOR.describe_http_error(error)

    assert "HTTP 403" in message
    assert "Resource not accessible by integration" in message
    assert "server=github.com" in message


def test_offline_audit_needs_no_paid_model_and_never_claims_clean_bill_of_health():
    audit = AUDITOR.request_audit(
        {"number": 1, "title": "test", "base": {"ref": "main"}, "head": {"ref": "core/selfdev-test"}},
        "===== app.py (modified) =====\n+value = 1\n",
    )
    assert audit["verdict"] == "insufficient_context"
    assert "cannot establish correctness" in audit["summary"]
    assert audit["findings"] == []


def test_offline_audit_flags_dangerous_added_patterns_with_filename():
    audit = AUDITOR.request_audit(
        {"number": 2, "title": "test", "base": {"ref": "main"}, "head": {"ref": "core/selfdev-test"}},
        "===== app.py (modified) =====\n+subprocess.run(command, shell=True)\n",
    )
    assert audit["verdict"] == "findings"
    assert audit["findings"][0]["severity"] == "high"
    assert audit["findings"][0]["file"] == "app.py"



def test_audit_reports_incomplete_context_when_a_changed_file_has_no_patch():
    audit = AUDITOR.request_audit(
        {"number": 12, "title": "binary change", "base": {"ref": "main"}, "head": {"ref": "core/selfdev-test"}},
        "===== backend/module.py (modified) =====\n+value = 1\n"
        "===== assets/model.bin (modified) =====\n[patch unavailable]",
    )

    assert audit["verdict"] == "insufficient_context"
    assert "audit is incomplete" in audit["summary"]
    assert "cannot rule out risky changes" in audit["summary"]


def test_fetch_pr_diff_paginates_all_changed_files(monkeypatch):
    calls = []

    def fake_api_request(path, token):
        calls.append(path)
        if path.endswith("/pulls/7"):
            return {"state": "open", "changed_files": 101}
        if "&page=1" in path:
            return [{"filename": f"file_{i}.py", "status": "modified", "patch": "@@ -1 +1 @@\n+pass"} for i in range(100)]
        if "&page=2" in path:
            return [{"filename": "last.py", "status": "modified", "patch": "@@ -1 +1 @@\n+pass"}]
        raise AssertionError(f"Unexpected pagination request: {path}")

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    pr, diff = AUDITOR.fetch_pr_diff("owner/repo", 7, "token")

    assert pr["state"] == "open"
    assert "file_99.py" in diff
    assert "last.py" in diff
    assert len([path for path in calls if "/files?" in path]) == 2


def test_fetch_pr_diff_marks_missing_patch_as_unavailable(monkeypatch):
    def fake_api_request(path, token):
        if path.endswith("/pulls/8"):
            return {"state": "open", "changed_files": 1}
        return [{"filename": "binary.dat", "status": "added"}]

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    _, diff = AUDITOR.fetch_pr_diff("owner/repo", 8, "token")

    assert "[patch unavailable]" in diff



def test_fetch_pr_diff_collects_more_than_three_hundred_files(monkeypatch):
    calls = []

    def fake_api_request(path, token):
        if path.endswith("/pulls/9"):
            return {"state": "open", "changed_files": 301}
        page = int(path.rsplit("page=", 1)[1])
        calls.append(page)
        count = 100 if page <= 3 else 1
        return [
            {"filename": f"file_{(page - 1) * 100 + index}.py", "status": "modified", "patch": "+pass"}
            for index in range(count)
        ]

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    _, diff = AUDITOR.fetch_pr_diff("owner/repo", 9, "token")

    assert len(calls) == 4
    assert "file_300.py" in diff


def test_fetch_pr_diff_fails_closed_when_api_pages_are_incomplete(monkeypatch):
    def fake_api_request(path, token):
        if path.endswith("/pulls/10"):
            return {"state": "open", "changed_files": 201}
        page = int(path.rsplit("page=", 1)[1])
        if page == 1:
            return [{"filename": f"file_{i}.py", "status": "modified", "patch": "+pass"} for i in range(100)]
        return [{"filename": "file_100.py", "status": "modified", "patch": "+pass"}]

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    import pytest
    with pytest.raises(RuntimeError, match="incomplete or inconsistent"):
        AUDITOR.fetch_pr_diff("owner/repo", 10, "token")


def test_fetch_pr_diff_rejects_more_than_github_file_api_limit(monkeypatch):
    def fake_api_request(path, token):
        if path.endswith("/pulls/11"):
            return {"state": "open", "changed_files": 3001}
        raise AssertionError("File pagination must not start for unsupported PR size")

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    import pytest
    with pytest.raises(RuntimeError, match="unsupported changed_files"):
        AUDITOR.fetch_pr_diff("owner/repo", 11, "token")
