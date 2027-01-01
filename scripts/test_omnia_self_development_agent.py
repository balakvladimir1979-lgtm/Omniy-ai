from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("omnia_self_development_agent.py")
SPEC = importlib.util.spec_from_file_location("omnia_self_development_agent", MODULE_PATH)
assert SPEC and SPEC.loader
AGENT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AGENT)


def patch_for(path: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n+++ b/{path}\n"
        "@@ -1 +1 @@\n-old\n+new\n"
    )


def test_accepts_patch_inside_backend_python_scope():
    AGENT.validate_patch(patch_for("backend/omnia_logic.py"))


def test_rejects_workflow_or_configuration_changes():
    for path in (".github/workflows/release.yml", "backend/.env", "README.md", "pyproject.toml"):
        try:
            AGENT.validate_patch(patch_for(path))
        except ValueError:
            continue
        raise AssertionError(f"disallowed path accepted: {path}")


def test_rejects_parent_path_traversal():
    try:
        AGENT.validate_patch(patch_for("backend/../../.github/workflows/x.yml"))
    except ValueError:
        return
    raise AssertionError("path traversal patch was accepted")


def test_rejects_new_files_in_initial_stage():
    patch = (
        "diff --git a/backend/new_module.py b/backend/new_module.py\n"
        "--- /dev/null\n+++ b/backend/new_module.py\n"
        "@@ -0,0 +1 @@\n+print('new')\n"
    )
    try:
        AGENT.validate_patch(patch)
    except ValueError:
        return
    raise AssertionError("new-file patch was accepted")


def test_rejects_empty_and_oversized_patches():
    for patch in ("", "x" * (AGENT.MAX_PATCH_CHARS + 1)):
        try:
            AGENT.validate_patch(patch)
        except ValueError:
            continue
        raise AssertionError("invalid patch was accepted")

def test_rejects_self_modification_of_agent_and_guard_tests():
    for path in (
        "scripts/omnia_self_development_agent.py",
        "scripts/omnia_self_development_review.py",
        "scripts/test_omnia_self_development_agent.py",
        "scripts/omnia_self_development_auditor.py",
        "scripts/test_omnia_self_development_auditor.py",
        "scripts/omnia_self_development_future_guard.py",
        "scripts/test_omnia_self_development_future_guard.py",
    ):
        try:
            AGENT.validate_patch(patch_for(path))
        except ValueError:
            continue
        raise AssertionError(f"protected self-development file accepted: {path}")


def test_rejects_file_deletions():
    patch = (
        "diff --git a/backend/omnia_logic.py b/backend/omnia_logic.py\\n"
        "--- a/backend/omnia_logic.py\\n+++ /dev/null\\n"
        "@@ -1 +0,0 @@\\n-old\\n"
    )
    try:
        AGENT.validate_patch(patch)
    except ValueError:
        return
    raise AssertionError("file deletion patch was accepted")

def test_rejects_mode_changes_and_renames():
    for header in (
        "new mode 120000\n",
        "rename from backend/omnia_logic.py\nrename to docs/renamed.md\n",
        "old mode 100644\nnew mode 100755\n",
    ):
        patch = patch_for("backend/omnia_logic.py").replace(
            "@@ -1 +1 @@\n", header + "@@ -1 +1 @@\n"
        )
        try:
            AGENT.validate_patch(patch)
        except ValueError:
            continue
        raise AssertionError(f"mode/rename header accepted: {header!r}")


def test_rejects_symlink_paths_and_nonexistent_targets(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    backend = root / "backend"
    backend.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "target.py").write_text("value = 1\n", encoding="utf-8")
    (backend / "linked").symlink_to(outside, target_is_directory=True)
    (backend / "safe.py").write_text("value = 1\n", encoding="utf-8")
    monkeypatch.setattr(AGENT, "ROOT", root)

    try:
        AGENT.validate_patch(patch_for("backend/linked/target.py"))
    except ValueError:
        pass
    else:
        raise AssertionError("symlink traversal was accepted")

    try:
        AGENT.validate_patch(patch_for("backend/not_created.py"))
    except ValueError:
        pass
    else:
        raise AssertionError("new target path was accepted")


def test_sandbox_uses_offline_non_root_read_only_docker():
    command = AGENT.sandbox_docker_run_command("omnia-selfdev-tests:test")
    assert "--network=none" in command
    assert "--read-only" in command
    assert "--cap-drop=ALL" in command
    assert "--security-opt=no-new-privileges" in command
    assert "--user=10001:10001" in command
    assert "--memory=4g" in command
    assert "--cpus=2" in command
    assert command[-1] == "omnia-selfdev-tests:test"


def test_sandbox_image_runs_complete_backend_suite():
    dockerfile = AGENT.sandbox_dockerfile()
    assert 'CMD ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]' in dockerfile
    assert "COPY backend/requirements.txt" in dockerfile
    assert "USER 10001:10001" in dockerfile


def test_source_snapshot_skips_symlinked_files(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    scripts = root / "scripts"
    scripts.mkdir(parents=True)
    outside = tmp_path / "outside.md"
    outside.write_text("PRIVATE_OUTSIDE_CONTENT", encoding="utf-8")
    (scripts / "linked.md").symlink_to(outside)
    (scripts / "safe.md").write_text("SAFE_REPOSITORY_CONTENT", encoding="utf-8")
    monkeypatch.setattr(AGENT, "ROOT", root)
    monkeypatch.setattr(
        AGENT, "run",
        lambda args, **kwargs: "scripts/linked.md\nscripts/safe.md"
    )

    snapshot = AGENT.collect_source_snapshot()

    assert "SAFE_REPOSITORY_CONTENT" in snapshot
    assert "PRIVATE_OUTSIDE_CONTENT" not in snapshot


def test_missing_runtime_configuration_lists_each_missing_prerequisite():
    assert AGENT.missing_runtime_configuration("", "", "", 0) == [
        "GH_TOKEN", "OPENAI_API_KEY", "OMNIA_SELFDEV_MODEL",
        "OMNIA_BRANCH_PROTECTION_TOKEN", "ISSUE_NUMBER"
    ]


def test_complete_runtime_configuration_has_no_missing_prerequisites():
    assert AGENT.missing_runtime_configuration(
        "github-token", "openai-key", "configured-model", 123, "branch-protection-read-token"
    ) == []


def test_runtime_configuration_rejects_boolean_and_nonpositive_issue_numbers():
    for issue_number in (True, False, 0, -1):
        assert "ISSUE_NUMBER" in AGENT.missing_runtime_configuration(
            "github-token", "openai-key", "configured-model", issue_number,
            "branch-protection-read-token"
        )


def test_agent_refuses_to_run_when_main_is_unprotected(monkeypatch):
    monkeypatch.setattr(AGENT.os, "environ", {"GITHUB_REPOSITORY": "owner/repo"})
    monkeypatch.setattr(AGENT, "github_json", lambda path, token: {"protected": False})
    try:
        AGENT.require_protected_main_branch("github-token")
    except RuntimeError as error:
        assert "main as unprotected" in str(error)
    else:
        raise AssertionError("unprotected main was accepted")


def test_agent_requires_enforced_human_review_and_no_force_push_or_deletion(monkeypatch):
    monkeypatch.setattr(AGENT.os, "environ", {"GITHUB_REPOSITORY": "owner/repo"})
    def response(path, token):
        if path.endswith("/branches/main"):
            return {"protected": True}
        return {
            "required_pull_request_reviews": {"required_approving_review_count": 1},
            "enforce_admins": {"enabled": True},
            "allow_force_pushes": {"enabled": False},
            "allow_deletions": {"enabled": False},
            "required_status_checks": {"strict": True, "contexts": list(AGENT.REQUIRED_MAIN_CHECKS), "checks": []},
        }
    monkeypatch.setattr(AGENT, "github_json", response)
    AGENT.require_protected_main_branch("github-token")


def test_agent_rejects_protection_without_required_approval(monkeypatch):
    monkeypatch.setattr(AGENT.os, "environ", {"GITHUB_REPOSITORY": "owner/repo"})
    def response(path, token):
        if path.endswith("/branches/main"):
            return {"protected": True}
        return {
            "required_pull_request_reviews": {"required_approving_review_count": 0},
            "enforce_admins": {"enabled": True},
            "allow_force_pushes": {"enabled": False},
            "allow_deletions": {"enabled": False},
            "required_status_checks": {"strict": True, "contexts": list(AGENT.REQUIRED_MAIN_CHECKS), "checks": []},
        }
    monkeypatch.setattr(AGENT, "github_json", response)
    try:
        AGENT.require_protected_main_branch("github-token")
    except RuntimeError as error:
        assert "at least one pull-request approval" in str(error)
    else:
        raise AssertionError("protection without approval was accepted")


def test_agent_rejects_protection_that_does_not_enforce_admins(monkeypatch):
    monkeypatch.setattr(AGENT.os, "environ", {"GITHUB_REPOSITORY": "owner/repo"})
    def response(path, token):
        if path.endswith("/branches/main"):
            return {"protected": True}
        return {
            "required_pull_request_reviews": {"required_approving_review_count": 1},
            "enforce_admins": {"enabled": False},
            "allow_force_pushes": {"enabled": False},
            "allow_deletions": {"enabled": False},
            "required_status_checks": {"strict": True, "contexts": list(AGENT.REQUIRED_MAIN_CHECKS), "checks": []},
        }
    monkeypatch.setattr(AGENT, "github_json", response)
    try:
        AGENT.require_protected_main_branch("github-token")
    except RuntimeError as error:
        assert "enforce the rule for administrators" in str(error)
    else:
        raise AssertionError("non-enforced protection was accepted")


def test_agent_blocks_secret_like_values_before_model_submission():
    for value in (
        "sk-" + "A" * 24,
        "ghp_" + "b" * 30,
        "github_pat_" + "c" * 30,
        "AKIA1234567890ABCDEF",
        "-----BEGIN RSA PRIVATE KEY-----",
        'api_key="a-long-secret-value"',
    ):
        try:
            AGENT.ensure_no_secret_like_values(value)
        except ValueError as error:
            assert "Secret-like" in str(error)
        else:
            raise AssertionError("secret-like value was accepted")


def test_agent_allows_environment_variable_references_in_model_context():
    AGENT.ensure_no_secret_like_values(
        'api_key = os.getenv("OPENAI_API_KEY")\\npassword = None'
    )


def test_agent_rejects_pull_request_approval_bypass_actors(monkeypatch):
    monkeypatch.setattr(AGENT.os, "environ", {"GITHUB_REPOSITORY": "owner/repo"})
    def response(path, token):
        if path.endswith("/branches/main"):
            return {"protected": True}
        return {
            "required_pull_request_reviews": {
                "required_approving_review_count": 1,
                "bypass_pull_request_allowances": {
                    "apps": [{"id": 1, "slug": "github-actions"}],
                    "teams": [],
                    "users": [],
                },
            },
            "enforce_admins": {"enabled": True},
            "allow_force_pushes": {"enabled": False},
            "allow_deletions": {"enabled": False},
            "required_status_checks": {"strict": True, "contexts": list(AGENT.REQUIRED_MAIN_CHECKS), "checks": []},
        }
    monkeypatch.setattr(AGENT, "github_json", response)
    try:
        AGENT.require_protected_main_branch("branch-protection-read-token")
    except RuntimeError as error:
        assert "no pull-request approval bypass actors" in str(error)
    else:
        raise AssertionError("approval bypass actor was accepted")


def test_agent_rejects_missing_or_non_strict_required_status_checks(monkeypatch):
    monkeypatch.setattr(AGENT.os, "environ", {"GITHUB_REPOSITORY": "owner/repo"})
    def response(path, token):
        if path.endswith("/branches/main"):
            return {"protected": True}
        return {
            "required_pull_request_reviews": {"required_approving_review_count": 1},
            "enforce_admins": {"enabled": True},
            "allow_force_pushes": {"enabled": False},
            "allow_deletions": {"enabled": False},
            "required_status_checks": {"strict": False, "contexts": list(AGENT.REQUIRED_MAIN_CHECKS), "checks": []},
        }
    monkeypatch.setattr(AGENT, "github_json", response)
    try:
        AGENT.require_protected_main_branch("branch-protection-read-token")
    except RuntimeError as error:
        assert "require strict status checks" in str(error)
    else:
        raise AssertionError("non-strict required status checks were accepted")


def test_agent_rejects_branch_protection_missing_omnia_required_checks(monkeypatch):
    monkeypatch.setattr(AGENT.os, "environ", {"GITHUB_REPOSITORY": "owner/repo"})
    def response(path, token):
        if path.endswith("/branches/main"):
            return {"protected": True}
        return {
            "required_pull_request_reviews": {"required_approving_review_count": 1},
            "enforce_admins": {"enabled": True},
            "allow_force_pushes": {"enabled": False},
            "allow_deletions": {"enabled": False},
            "required_status_checks": {"strict": True, "contexts": ["Backend checks"], "checks": []},
        }
    monkeypatch.setattr(AGENT, "github_json", response)
    try:
        AGENT.require_protected_main_branch("branch-protection-read-token")
    except RuntimeError as error:
        assert "OMNIA backend tests" in str(error)
    else:
        raise AssertionError("incomplete required CI check set was accepted")


def test_rejects_modification_of_any_existing_test_file():
    for path in (
        "backend/test_main.py",
        "backend/omnia_logic_test.py",
        "scripts/test_helper.py",
        "scripts/helper_test.py",
    ):
        try:
            AGENT.validate_patch(patch_for(path))
        except ValueError:
            continue
        raise AssertionError(f"test file modification was accepted: {path}")


def test_rejects_migration_deployment_and_infrastructure_paths():
    for path in (
        "backend/migrations/0001_initial.py",
        "backend/alembic/versions/revision.py",
        "backend/deploy/release.py",
        "backend/production/settings.py",
        "scripts/infra/update.py",
    ):
        try:
            AGENT.validate_patch(patch_for(path))
        except ValueError:
            continue
        raise AssertionError(f"restricted operational path was accepted: {path}")
