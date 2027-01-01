from __future__ import annotations

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("omnia_self_development_review.py")
SPEC = importlib.util.spec_from_file_location("omnia_self_development_review", MODULE_PATH)
assert SPEC and SPEC.loader
REVIEWER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(REVIEWER)


def test_missing_review_configuration_lists_each_missing_prerequisite():
    assert REVIEWER.missing_review_configuration("", "", "") == [
        "GH_TOKEN",
        "OPENAI_API_KEY",
        "OMNIA_SELFDEV_MODEL",
    ]


def test_complete_review_configuration_is_accepted():
    assert REVIEWER.missing_review_configuration(
        "github-token", "openai-key", "configured-model"
    ) == []


def test_partial_review_configuration_fails_closed():
    assert REVIEWER.missing_review_configuration(
        "github-token", "", "configured-model"
    ) == ["OPENAI_API_KEY"]
    assert REVIEWER.missing_review_configuration(
        "github-token", "openai-key", ""
    ) == ["OMNIA_SELFDEV_MODEL"]


def test_main_returns_failure_before_github_side_effects_when_unconfigured(monkeypatch):
    monkeypatch.setattr(REVIEWER.os, "environ", {})
    monkeypatch.setattr(
        REVIEWER,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("GitHub command must not run")),
    )
    assert REVIEWER.main() == 2
