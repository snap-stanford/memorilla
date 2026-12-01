"""Tests for the ``MemoryLLM`` attention implementation fallback."""

import logging

import pytest

import memorilla.llm as llm_module


@pytest.mark.parametrize(
    ("requested", "available", "expected"),
    [
        ("flash_attention_2", False, "sdpa"),
        ("flash_attention_2", True, "flash_attention_2"),
        ("sdpa", False, "sdpa"),
    ],
)
def test_resolve_attn_implementation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, requested: str, available: bool, expected: str
) -> None:
    """``flash_attention_2`` falls back to ``sdpa`` with a warning only when it is unavailable."""
    monkeypatch.setattr(llm_module, "is_flash_attn_2_available", lambda: available)
    with caplog.at_level(logging.WARNING, logger="memorilla.llm"):
        assert llm_module._resolve_attn_implementation(requested) == expected
    assert bool(caplog.records) == (expected != requested)
