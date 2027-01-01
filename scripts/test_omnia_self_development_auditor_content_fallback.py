from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import urllib.error
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("omnia_self_development_auditor.py")
SPEC = importlib.util.spec_from_file_location("omnia_self_development_auditor_content_fallback", MODULE_PATH)
assert SPEC and SPEC.loader
AUDITOR = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDITOR)


def github_blob(source: str) -> dict:
    raw = source.encode("utf-8")
    sha = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
    return {
        "type": "file",
        "encoding": "base64",
        "content": base64.b64encode(raw).decode("ascii"),
        "size": len(raw),
        "sha": sha,
    }


def test_pagination_uses_exact_changed_file_count(monkeypatch):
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


def test_reconstructs_missing_patch_from_sha_verified_blobs(monkeypatch):
    old_blob = github_blob("value = 1\n")
    new_blob = github_blob("value = 1\nvalue = 2\n")

    def fake_api_request(path, token):
        if path.endswith("/pulls/8"):
            return {
                "state": "open",
                "changed_files": 1,
                "base": {"sha": "base-sha"},
                "head": {"sha": "head-sha"},
            }
        if "/pulls/8/files?" in path:
            return [{"filename": "src/app.py", "status": "modified", "sha": new_blob["sha"]}]
        if path.endswith("/contents/src/app.py?ref=base-sha"):
            return old_blob
        if path.endswith("/contents/src/app.py?ref=head-sha"):
            return new_blob
        raise AssertionError(f"Unexpected API request: {path}")

    monkeypatch.setattr(AUDITOR, "api_request", fake_api_request)
    _, diff = AUDITOR.fetch_pr_diff("owner/repo", 8, "token")

    assert "===== src/app.py (modified) =====" in diff
    assert "+value = 2" in diff


def test_fails_closed_when_required_blob_is_unavailable(monkeypatch):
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


def test_rejects_mismatched_changed_file_count(monkeypatch):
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


def test_rejects_file_count_beyond_local_limit(monkeypatch):
    monkeypatch.setattr(AUDITOR, "api_request", lambda path, token: {"state": "open", "changed_files": 3001})
    try:
        AUDITOR.fetch_pr_diff("owner/repo", 11, "token")
    except RuntimeError as error:
        assert "local audit limit is 3000" in str(error)
    else:
        raise AssertionError("PR beyond the supported file limit was accepted")


def test_rejects_blob_sha_mismatch(monkeypatch):
    payload = github_blob("trusted = True\n")
    payload["sha"] = "0" * 40
    monkeypatch.setattr(AUDITOR, "api_request", lambda path, token: payload)
    try:
        AUDITOR.fetch_text_file("owner/repo", "app.py", "head-sha", "token")
    except RuntimeError as error:
        assert "Git blob SHA verification failed" in str(error)
    else:
        raise AssertionError("Content with a mismatched Git blob SHA was accepted")
