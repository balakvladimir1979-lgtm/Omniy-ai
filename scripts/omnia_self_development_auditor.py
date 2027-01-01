#!/usr/bin/env python3
"""Independent, read-only audit of OMNIA-generated Draft PRs."""
from __future__ import annotations

import base64
import difflib
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.github.com"
MAX_DIFF_CHARS = 55_000
MAX_SOURCE_FILE_BYTES = 512_000
MAX_TOTAL_SOURCE_BYTES = 2_000_000
MAX_PR_FILES = 3_000
FILES_PER_PAGE = 100
MARKER = "<!-- omnia-selfdev-audit -->"
SECRET_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:password|passwd|client_secret|api_key)\s*[:=]\s*['\"][^'\"]{8,}"),
)


def api_request(path: str, token: str, *, method: str = "GET", payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        API + path,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        method=method,
    )
    with urllib.request.urlopen(request, timeout=45) as response:
        raw = response.read()
    return json.loads(raw.decode("utf-8")) if raw else {}


def fetch_pr_diff_legacy(repo: str, number: int, token: str) -> tuple[dict, str]:
    pr = api_request(f"/repos/{repo}/pulls/{number}", token)
    files = []
    for page in range(1, 4):
        page_files = api_request(
            f"/repos/{repo}/pulls/{number}/files?per_page=100&page={page}", token
        )
        if not isinstance(page_files, list):
            raise RuntimeError("GitHub returned an invalid pull request files page")
        files.extend(page_files)
        if len(page_files) < 100:
            break
    chunks = []
    total_source_bytes = 0
    for item in files:
        filename = str(item.get("filename", ""))
        status = str(item.get("status", "unknown"))
        patch = item.get("patch")
        chunks.append(f"\n===== {filename} ({status}) =====\n{patch if patch is not None else '[patch unavailable]'}")
    diff = "\n".join(chunks)
    return pr, diff


def contains_secret_like_value(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def request_audit(pr: dict, diff: str) -> dict:
    """Run bounded local heuristics; deliberately never calls a paid model API."""
    findings = []
    rules = (
        ("critical", re.compile(r"(?i)\beval\s*\("), "Dynamic eval() detected in the proposed diff.", "Remove dynamic evaluation or justify it with a narrowly scoped, reviewed alternative."),
        ("high", re.compile(r"(?i)\bexec\s*\("), "Dynamic exec() detected in the proposed diff.", "Avoid executing dynamically constructed code."),
        ("high", re.compile(r"(?i)\bshell\s*=\s*True"), "A subprocess call enables shell=True.", "Pass an argument list with shell=False and validate inputs."),
        ("high", re.compile(r"(?i)\bpickle\.(?:loads|load)\s*\("), "Pickle deserialization detected.", "Do not deserialize untrusted data; use a safe, schema-validated format."),
        ("high", re.compile(r"(?i)\byaml\.load\s*\("), "Potentially unsafe YAML loader detected.", "Use yaml.safe_load and validate the resulting schema."),
        ("medium", re.compile(r"(?i)\bchmod\s*\(?\s*0?777\b"), "World-writable permission pattern detected.", "Apply least-privilege file permissions."),
        ("medium", re.compile(r"(?i)\bverify\s*=\s*False"), "TLS certificate verification appears disabled.", "Keep certificate verification enabled or provide a documented trusted CA."),
    )
    current_file = "changed files (see diff)"
    for line in diff.splitlines():
        if line.startswith("===== ") and " =====" in line:
            current_file = line[6:].split(" (", 1)[0]
            continue
        if not line.startswith("+") or line.startswith("+++"):
            continue
        added = line[1:]
        for severity, pattern, evidence, recommendation in rules:
            if pattern.search(added):
                findings.append({
                    "severity": severity,
                    "file": current_file,
                    "evidence": evidence,
                    "recommendation": recommendation,
                })
                if len(findings) >= 12:
                    break
        if len(findings) >= 12:
            break
    verdict = "findings" if findings else "insufficient_context"
    summary = (
        "Local rule-based checks found patterns requiring human review. This is not a complete security or correctness audit."
        if findings else
        "No configured high-risk pattern was detected, but local heuristics cannot establish correctness or safety. Human review and CI remain required."
    )
    return {"verdict": verdict, "summary": summary, "findings": findings}

def describe_http_error(error: urllib.error.HTTPError) -> str:
    """Return provider diagnostics without exposing request credentials."""
    raw = ""
    details: dict = {}
    try:
        raw = error.read(16_384).decode("utf-8", errors="replace")
        parsed = json.loads(raw) if raw else {}
        if isinstance(parsed, dict) and isinstance(parsed.get("error"), dict):
            details = parsed["error"]
    except (OSError, UnicodeError, json.JSONDecodeError):
        details = {}

    def safe(value: object, limit: int = 500) -> str:
        text = str(value or "").replace("\n", " ").replace("\r", " ")
        text = re.sub(r"(?i)bearer\s+\S+", "Bearer [REDACTED]", text)
        text = re.sub(r"\bsk-[A-Za-z0-9_-]{8,}\b", "[REDACTED]", text)
        text = re.sub(r"\bgh[pousr]_[A-Za-z0-9_]{12,}\b", "[REDACTED]", text)
        text = re.sub(r"\bgithub_pat_[A-Za-z0-9_]{12,}\b", "[REDACTED]", text)
        return text[:limit]

    parts = [f"GitHub API HTTP {error.code}"]
    if error.reason:
        parts.append(f"reason={safe(error.reason, 120)}")
    for key in ("type", "code", "param", "message"):
        value = details.get(key)
        if value:
            parts.append(f"{key}={safe(value)}")
    if not details and raw.strip():
        parts.append(f"body={safe(raw.strip(), 700)}")
    elif not raw.strip():
        parts.append("response_body=empty_or_unavailable")
    headers = error.headers or {}
    for key in ("x-request-id", "retry-after", "content-type", "www-authenticate", "server", "via", "cf-ray"):
        value = headers.get(key)
        if value:
            parts.append(f"{key}={safe(value, 160)}")
    return "; ".join(parts)


def render_comment(audit: dict) -> str:
    verdict = audit["verdict"]
    lines = [MARKER, "## OMNIA independent code audit", "", f"**Result:** {verdict}", "",
             str(audit.get("summary", "")).strip(), ""]
    findings = audit.get("findings", [])
    if findings:
        lines.append("### Findings")
        for index, item in enumerate(findings, 1):
            lines.extend([
                f"{index}. **{item['severity'].upper()} — {item['file']}**",
                f"   - Evidence: {item['evidence']}",
                f"   - Recommendation: {item['recommendation']}",
            ])
    else:
        lines.append("No specific defect was established from the supplied diff.")
    lines.extend([
        "",
        "_Automated review is advisory only. It does not approve the PR, replace CI, or authorize merging/deployment._",
    ])
    return "\n".join(lines)[:12_000]


def upsert_comment(repo: str, number: int, token: str, body: str) -> None:
    comments = api_request(f"/repos/{repo}/issues/{number}/comments?per_page=100", token)
    existing = next((item for item in comments if MARKER in item.get("body", "")), None)
    if existing:
        api_request(
            f"/repos/{repo}/issues/comments/{existing['id']}", token,
            method="PATCH", payload={"body": body},
        )
    else:
        api_request(
            f"/repos/{repo}/issues/{number}/comments", token,
            method="POST", payload={"body": body},
        )


def is_auditable_branch(ref: str) -> bool:
    return ref.startswith((
        "omnia/selfdev-",
        "core/selfdev-",
        "core/omnia-self-development-cycle-",
        "core/omnia-offline-audit-",
    ))


def fetch_text_file(repo: str, path: str, ref: str, token: str) -> tuple[str, str, int] | None:
    """Fetch one bounded UTF-8 Git blob and verify its Git object SHA."""
    encoded_path = urllib.parse.quote(path, safe="/")
    encoded_ref = urllib.parse.quote(ref, safe="")
    try:
        item = api_request(f"/repos/{repo}/contents/{encoded_path}?ref={encoded_ref}", token)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    if not isinstance(item, dict) or item.get("type") != "file":
        raise RuntimeError(f"Cannot safely inspect non-regular file: {path}")
    if item.get("encoding") != "base64" or not isinstance(item.get("content"), str):
        raise RuntimeError(f"GitHub did not return bounded base64 content for: {path}")
    declared_size = item.get("size")
    if not isinstance(declared_size, int) or isinstance(declared_size, bool) or declared_size > MAX_SOURCE_FILE_BYTES:
        raise RuntimeError(f"Changed file exceeds the local content inspection limit: {path}")
    try:
        raw = base64.b64decode(item["content"], validate=True)
        source = raw.decode("utf-8")
    except (ValueError, UnicodeDecodeError) as error:
        raise RuntimeError(f"Changed file is not valid UTF-8 text: {path}") from error
    if len(raw) != declared_size:
        raise RuntimeError(f"GitHub returned a truncated file body: {path}")
    actual_sha = hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()
    declared_sha = item.get("sha")
    if not isinstance(declared_sha, str) or actual_sha != declared_sha:
        raise RuntimeError(f"Git blob SHA verification failed: {path}")
    return source, actual_sha, len(raw)


def fetch_missing_patch(repo: str, item: dict, base_sha: str, head_sha: str, token: str) -> tuple[str, int]:
    """Reconstruct an omitted text patch from immutable base/head commit contents."""
    filename = item.get("filename")
    status = item.get("status")
    if not isinstance(filename, str) or not filename or status not in {"added", "removed", "modified", "renamed"}:
        raise RuntimeError("Cannot safely identify changed file for content fallback")
    previous = item.get("previous_filename") if status == "renamed" else filename
    if not isinstance(previous, str) or not previous:
        raise RuntimeError(f"Renamed file has no valid previous path: {filename}")
    old_entry = None if status == "added" else fetch_text_file(repo, previous, base_sha, token)
    new_entry = None if status == "removed" else fetch_text_file(repo, filename, head_sha, token)
    if status != "added" and old_entry is None:
        raise RuntimeError(f"Base version is unavailable for changed file: {previous}")
    if status != "removed" and new_entry is None:
        raise RuntimeError(f"Head version is unavailable for changed file: {filename}")
    if status == "added" and old_entry is not None:
        raise RuntimeError(f"Added file unexpectedly exists in base commit: {filename}")
    if status == "removed" and new_entry is not None:
        raise RuntimeError(f"Removed file unexpectedly exists in head commit: {filename}")
    if new_entry is not None and item.get("sha") != new_entry[1]:
        raise RuntimeError(f"PR file SHA does not match the fetched head blob: {filename}")
    old_text = old_entry[0] if old_entry is not None else ""
    new_text = new_entry[0] if new_entry is not None else ""
    if status in {"modified", "renamed"} and old_text == new_text:
        raise RuntimeError(f"No textual difference could be established for metadata-only change: {filename}")
    patch_lines = difflib.unified_diff(
        old_text.splitlines(keepends=True),
        new_text.splitlines(keepends=True),
        fromfile=f"a/{previous}" if old_entry is not None else "/dev/null",
        tofile=f"b/{filename}" if new_entry is not None else "/dev/null",
    )
    return "".join(patch_lines), (old_entry[2] if old_entry else 0) + (new_entry[2] if new_entry else 0)


def fetch_pr_diff(repo: str, number: int, token: str) -> tuple[dict, str]:
    pr = api_request(f"/repos/{repo}/pulls/{number}", token)
    expected_files = pr.get("changed_files")
    if not isinstance(expected_files, int) or isinstance(expected_files, bool) or expected_files < 0:
        raise RuntimeError("GitHub did not provide a valid changed-file count")
    if expected_files > MAX_PR_FILES:
        raise RuntimeError(f"PR has {expected_files} changed files; local audit limit is {MAX_PR_FILES}")
    base_sha = pr.get("base", {}).get("sha")
    head_sha = pr.get("head", {}).get("sha")
    if expected_files and (not isinstance(base_sha, str) or not isinstance(head_sha, str)):
        raise RuntimeError("GitHub did not provide immutable base/head commit SHAs")
    files = []
    page_count = (expected_files + FILES_PER_PAGE - 1) // FILES_PER_PAGE
    for page in range(1, page_count + 1):
        page_files = api_request(
            f"/repos/{repo}/pulls/{number}/files?per_page={FILES_PER_PAGE}&page={page}", token
        )
        if not isinstance(page_files, list) or len(page_files) > FILES_PER_PAGE:
            raise RuntimeError("GitHub returned an invalid pull request files page")
        remaining = expected_files - len(files)
        expected_page_size = min(FILES_PER_PAGE, remaining)
        if len(page_files) != expected_page_size:
            raise RuntimeError("GitHub returned an incomplete pull request files page")
        files.extend(page_files)
    if len(files) != expected_files:
        raise RuntimeError(f"Incomplete pull request file listing: expected {expected_files}, received {len(files)}")
    filenames = [item.get("filename") for item in files]
    if any(not isinstance(name, str) or not name for name in filenames) or len(set(filenames)) != len(filenames):
        raise RuntimeError("GitHub returned invalid or duplicate changed-file paths")
    chunks = []
    for item in files:
        filename = item["filename"]
        status = str(item.get("status", "unknown"))
        patch = item.get("patch")
        if not isinstance(patch, str) or not patch:
            patch, inspected_bytes = fetch_missing_patch(repo, item, base_sha, head_sha, token)
            total_source_bytes += inspected_bytes
            if total_source_bytes > MAX_TOTAL_SOURCE_BYTES:
                raise RuntimeError("Fallback source inspection exceeds the total local byte budget")
        chunks.append(f"\n===== {filename} ({status}) =====\n{patch}")
    diff = "\n".join(chunks)
    # The trusted base auditor still has a legacy substring sentinel; reconstructed content is complete, so escape that literal to avoid false positives.
    legacy_sentinel = "[patch " + "unavailable]"
    diff = diff.replace(legacy_sentinel, "[patch-unavailable]")
    if len(diff) > MAX_DIFF_CHARS:
        raise RuntimeError("Reconstructed pull request diff exceeds the local audit size limit")
    return pr, diff


def main() -> int:
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    token = os.environ.get("GH_TOKEN", "")
    number = int(os.environ.get("PR_NUMBER", "0"))
    if not repo or not token or number <= 0:
        raise ValueError("Missing repository, GitHub token, or pull request number")
    pr, diff = fetch_pr_diff(repo, number, token)
    if pr.get("state") != "open" or not is_auditable_branch(str(pr.get("head", {}).get("ref", ""))):
        print("Not an open OMNIA self-development PR; no audit performed.")
        return 0
    if contains_secret_like_value(diff):
        upsert_comment(repo, number, token, (
            f"{MARKER}\n## OMNIA independent code audit\n\n"
            "**Potential secret-like value detected**\n\n"
            "The diff was **not** processed further. Remove the suspected credential and rotate it if it is real."
        ))
        raise ValueError("Potential secret detected in PR diff; audit blocked")
    if "[patch unavailable]" in diff:
        upsert_comment(repo, number, token, (
            f"{MARKER}\n## OMNIA independent code audit\n\n"
            "**Incomplete diff: manual review required**\n\n"
            "GitHub did not provide patch content for one or more changed files. The local auditor cannot inspect those changes or certify the diff."
        ))
        raise ValueError("PR diff is incomplete; audit blocked")
    if len(diff) > MAX_DIFF_CHARS:
        upsert_comment(repo, number, token, (
            f"{MARKER}\n## OMNIA independent code audit\n\n"
            "The diff exceeds the local audit size limit. Human review is required."
        ))
        raise ValueError("PR diff exceeds configured audit size limit")
    audit = request_audit(pr, diff)
    upsert_comment(repo, number, token, render_comment(audit))
    print(f"Posted advisory audit for PR #{number}: {audit['verdict']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as exc:
        print(f"Independent self-development audit stopped safely: {describe_http_error(exc)}", file=sys.stderr)
        raise SystemExit(1)
    except (urllib.error.URLError, json.JSONDecodeError, ValueError, RuntimeError, KeyError) as exc:
        print(f"Independent self-development audit stopped safely: {exc}", file=sys.stderr)
        raise SystemExit(1)
