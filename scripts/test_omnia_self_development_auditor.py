from __future__ import annotations

import importlib.util
import urllib.error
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



def _github_blob(source: str) -> dict:
    import base64
    import hashlib

    raw = source.encode("utf-8")
    sha = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
    return {
        "type": "file",
        "encoding": "base64",
        "content": base64.b64encode(raw).decode("ascii"),
        "size": len(raw),
        "sha": sha,
    }


def test_fetch_pr_diff_paginates_using_the_exact_changed_file_count(monkeypatch):
    calls = []

    def fake_api_request(path, token):
        calls.append(path)
        if path.endswith("/pulls/7"):
            return {"state": "open", "changed_files": 201, "base": {"sha": "base"}, "head": {"sha": "head"}}
        if "/files?" in path:
            page = int(path.rsplit("page=", 1)[1])
            count = 100 if page < 3 else 1
            start_index = (page - 1) * 100
            return [
                {"filename": f"file_{i}.py", "status": "modified", "patch": "+pass"}
                for i in range(start_index, start_index + count)
            ]
        raise AssertionError(f"Unexpected API request: {path}")

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    pr, diff = AUDITOR.fetch_pr_diff("owner/repo", 7, "token")

    assert pr["changed_files"] == 201
    assert "file_200.py" in diff
    assert len([path for path in calls if "/files?" in path]) == 3


def test_fetch_pr_diff_reconstructs_missing_patch_from_sha_verified_blobs(monkeypatch):
    old_blob = _github_blob("value = 1\n")
    new_blob = _github_blob("value = 1\nvalue = 2\n")

    def fake_api_request(path, token):
        if path.endswith("/pulls/8"):
            return {
                "state": "open",
                "changed_files": 1,
                "base": {"sha": "base-sha"},
                "head": {"sha": "head-sha"},
            }
        if "/pulls/8/files?" in path:
            return [{
                "filename": "src/app.py",
                "status": "modified",
                "sha": new_blob["sha"],
            }]
        if path.endswith("/contents/src/app.py?ref=base-sha"):
            return old_blob
        if path.endswith("/contents/src/app.py?ref=head-sha"):
            return new_blob
        raise AssertionError(f"Unexpected API request: {path}")

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    _, diff = AUDITOR.fetch_pr_diff("owner/repo", 8, "token")

    assert "===== src/app.py (modified) =====" in diff
    assert "+value = 2" in diff


def test_fetch_pr_diff_fails_closed_when_a_required_blob_is_unavailable(monkeypatch):
    def fake_api_request(path, token):
        if path.endswith("/pulls/9"):
            return {
                "state": "open",
                "changed_files": 1,
                "base": {"sha": "base-sha"},
                "head": {"sha": "head-sha"},
            }
        if "/pulls/9/files?" in path:
            return [{"filename": "missing.py", "status": "modified", "sha": "new-sha"}]
        raise urllib.error.HTTPError(path, 404, "Not Found", {}, io.BytesIO(b""))

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    try:
        AUDITOR.fetch_pr_diff("owner/repo", 9, "token")
    except RuntimeError as error:
        assert "Base version is unavailable" in str(error)
    else:
        raise AssertionError("Audit accepted a changed file without its base content")


def test_fetch_pr_diff_rejects_mismatched_changed_file_count(monkeypatch):
    def fake_api_request(path, token):
        if path.endswith("/pulls/10"):
            return {"state": "open", "changed_files": 2, "base": {"sha": "base"}, "head": {"sha": "head"}}
        return [{"filename": "only_one.py", "status": "modified", "patch": "+pass"}]

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    try:
        AUDITOR.fetch_pr_diff("owner/repo", 10, "token")
    except RuntimeError as error:
        assert "incomplete pull request files page" in str(error)
    else:
        raise AssertionError("Incomplete changed-file listing was accepted")


def test_fetch_pr_diff_rejects_file_count_beyond_local_limit(monkeypatch):
    def fake_api_request(path, token):
        return {"state": "open", "changed_files": 3001}

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    try:
        AUDITOR.fetch_pr_diff("owner/repo", 11, "token")
    except RuntimeError as error:
        assert "local audit limit is 3000" in str(error)
    else:
        raise AssertionError("PR beyond the supported file limit was accepted")


def test_fetch_text_file_rejects_blob_sha_mismatch(monkeypatch):
    payload = _github_blob("trusted = True\n")
    payload["sha"] = "0" * 40
    monkeypatch.setattr(AUDITOR, "api_request", lambda path, token: payload)
    try:
        AUDITOR.fetch_text_file("owner/repo", "app.py", "head-sha", "token")
    except RuntimeError as error:
        assert "Git blob SHA verification failed" in str(error)
    else:
        raise AssertionError("Content with a mismatched Git blob SHA was accepted")
