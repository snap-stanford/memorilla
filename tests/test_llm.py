"""Tests for ``MemoryLLM`` attention fallback and ``inject_memory``."""

import logging
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast

import memorilla.llm as llm_module
from memorilla.llm import MemoryLLM, inject_memory
from memorilla.memory import MemoryModule
from tests.helpers import EMBEDDING_DIM, build_tokenizer

HIDDEN_SIZE = 16
NUM_MEMORIES = 2


class FakeDecoder(nn.Module):
    """Minimal stand-in for a Hugging Face causal LM used to test ``MemoryLLM`` without network access."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = HIDDEN_SIZE) -> None:
        """Initialise the embedding table.

        Args:
            vocab_size: Initial vocabulary size.
            hidden_size: Embedding width.
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)

    def get_input_embeddings(self) -> nn.Embedding:
        """Return the token embedding table."""
        return self.embed_tokens

    def resize_token_embeddings(self, new_num_tokens: int) -> nn.Embedding:
        """Resize the token embedding table to ``new_num_tokens``."""
        self.embed_tokens = nn.Embedding(new_num_tokens, self.hidden_size)
        return self.embed_tokens

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> CausalLMOutputWithPast:
        """Return dummy logits shaped ``[batch, seq_len, vocab]``."""
        logits = inputs_embeds @ self.embed_tokens.weight.T
        loss = logits.mean() if labels is not None else None
        return CausalLMOutputWithPast(loss=loss, logits=logits)


def make_memory() -> MemoryModule:
    """Build a small ``MemoryModule`` for testing."""
    torch.manual_seed(0)
    return MemoryModule(EMBEDDING_DIM, HIDDEN_SIZE, num_memories=NUM_MEMORIES, num_heads=2, dropout=0.0)


def stub_huggingface_loaders(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Stub ``AutoModelForCausalLM.from_pretrained`` and ``AutoTokenizer.from_pretrained``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        Dictionary recording the keyword arguments passed to ``AutoModelForCausalLM.from_pretrained``.
    """
    recorded: dict[str, Any] = {}

    def fake_model_from_pretrained(decoder: str, **kwargs: Any) -> FakeDecoder:
        recorded["decoder"] = decoder
        recorded.update(kwargs)
        return FakeDecoder()

    monkeypatch.setattr(llm_module.AutoModelForCausalLM, "from_pretrained", fake_model_from_pretrained)
    monkeypatch.setattr(llm_module.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: build_tokenizer())
    return recorded


def test_flash_attention_falls_back_to_sdpa_without_cuda(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When CUDA is unavailable, ``flash_attention_2`` switches to ``sdpa`` and logs a warning."""
    recorded = stub_huggingface_loaders(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with caplog.at_level(logging.WARNING, logger="memorilla.llm"):
        MemoryLLM("fake-decoder", make_memory())

    assert recorded["attn_implementation"] == "sdpa"
    assert "CUDA is not available" in caplog.text
    assert "sdpa" in caplog.text


def test_flash_attention_falls_back_to_sdpa_when_flash_attn_missing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """On CUDA without ``flash_attn``, ``flash_attention_2`` switches to ``sdpa`` and logs a warning."""
    recorded = stub_huggingface_loaders(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    def fake_import_module(name: str) -> ModuleType:
        if name == "flash_attn":
            raise ModuleNotFoundError("No module named 'flash_attn'")
        raise AssertionError(f"Unexpected import: {name}")

    monkeypatch.setattr(llm_module.importlib, "import_module", fake_import_module)

    with caplog.at_level(logging.WARNING, logger="memorilla.llm"):
        MemoryLLM("fake-decoder", make_memory())

    assert recorded["attn_implementation"] == "sdpa"
    assert "flash_attn could not be imported" in caplog.text
    assert "sdpa" in caplog.text


def test_flash_attention_kept_when_cuda_and_flash_attn_available(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """When CUDA and ``flash_attn`` are both available, ``flash_attention_2`` is kept without warning."""
    recorded = stub_huggingface_loaders(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(llm_module.importlib, "import_module", lambda name: ModuleType(name))

    with caplog.at_level(logging.WARNING, logger="memorilla.llm"):
        MemoryLLM("fake-decoder", make_memory())

    assert recorded["attn_implementation"] == "flash_attention_2"
    assert caplog.records == []


@pytest.mark.parametrize("attn_implementation", ["sdpa", "eager"])
def test_explicit_non_flash_attention_preserved_without_warning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, attn_implementation: str
) -> None:
    """Explicit non-FlashAttention backends are passed through unchanged without warnings."""
    recorded = stub_huggingface_loaders(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with caplog.at_level(logging.WARNING, logger="memorilla.llm"):
        MemoryLLM("fake-decoder", make_memory(), attn_implementation=attn_implementation)

    assert recorded["attn_implementation"] == attn_implementation
    assert caplog.records == []


def test_inject_memory_replaces_placeholder_positions() -> None:
    """``inject_memory`` scatters memory tokens into ``<|memory|>`` slots while preserving gradients."""
    inputs_embeds = torch.zeros(2, 4, HIDDEN_SIZE)
    memory_tokens = torch.arange(2 * NUM_MEMORIES * HIDDEN_SIZE, dtype=torch.float32).reshape(
        2, NUM_MEMORIES, HIDDEN_SIZE
    )
    memory_tokens.requires_grad_(True)
    input_ids = torch.tensor([[1, 99, 2, 99], [99, 99, 3, 4]])

    out = inject_memory(inputs_embeds, memory_tokens, input_ids, memory_token_id=99)
    torch.testing.assert_close(out[0, [1, 3]], memory_tokens[0])
    torch.testing.assert_close(out[1, [0, 1]], memory_tokens[1])
    torch.testing.assert_close(out[0, [0, 2]], torch.zeros(2, HIDDEN_SIZE))

    out.sum().backward()
    assert memory_tokens.grad is not None
    torch.testing.assert_close(memory_tokens.grad, torch.ones_like(memory_tokens))
