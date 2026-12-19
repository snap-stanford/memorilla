"""Tests for the per-row memory-placeholder contract of ``inject_memory``, on small synthetic tensors."""

import pytest
import torch

from memorilla.llm import inject_memory

MEMORY_TOKEN_ID = 7
HIDDEN_SIZE = 4


def test_inject_memory_replaces_each_placeholder_with_its_memory_token() -> None:
    """Well-formed inputs keep every non-placeholder embedding and receive their memory token at each placeholder.

    The placeholder positions are compared with ``allclose``: ``inject_memory`` writes them through a
    ``scatter_add`` of ``memory - original``, which reproduces the memory token only up to floating-point
    rounding. The untouched positions are compared exactly.
    """
    input_ids = torch.tensor([[1, MEMORY_TOKEN_ID, 2, MEMORY_TOKEN_ID, 3]])
    inputs_embeds = torch.randn(1, 5, HIDDEN_SIZE)
    memory_tokens = torch.randn(1, 2, HIDDEN_SIZE)
    output = inject_memory(inputs_embeds, memory_tokens, input_ids, MEMORY_TOKEN_ID)
    assert output.shape == inputs_embeds.shape
    assert torch.allclose(output[0, 1], memory_tokens[0, 0])
    assert torch.allclose(output[0, 3], memory_tokens[0, 1])
    for position in (0, 2, 4):
        assert torch.equal(output[0, position], inputs_embeds[0, position])


def test_inject_memory_rejects_uneven_placeholder_counts() -> None:
    """Rows holding 3 and 5 placeholders against 4 memory tokens raise instead of splicing across examples."""
    input_ids = torch.tensor(
        [
            [MEMORY_TOKEN_ID, MEMORY_TOKEN_ID, MEMORY_TOKEN_ID, 1, 2, 3],
            [MEMORY_TOKEN_ID, MEMORY_TOKEN_ID, MEMORY_TOKEN_ID, MEMORY_TOKEN_ID, MEMORY_TOKEN_ID, 1],
        ]
    )
    inputs_embeds = torch.randn(2, 6, HIDDEN_SIZE)
    memory_tokens = torch.randn(2, 4, HIDDEN_SIZE)  # 8 tokens, matching the 8 placeholders in total
    with pytest.raises(ValueError, match=r"\[3, 5\]"):
        inject_memory(inputs_embeds, memory_tokens, input_ids, MEMORY_TOKEN_ID)


def test_inject_memory_rejects_a_uniformly_wrong_placeholder_count() -> None:
    """Rows uniformly short of the expected count raise, naming the collator and the chat template as causes."""
    input_ids = torch.tensor([[MEMORY_TOKEN_ID, 1, 2], [2, MEMORY_TOKEN_ID, 1]])
    inputs_embeds = torch.randn(2, 3, HIDDEN_SIZE)
    memory_tokens = torch.randn(2, 2, HIDDEN_SIZE)
    with pytest.raises(ValueError, match="collator"):
        inject_memory(inputs_embeds, memory_tokens, input_ids, MEMORY_TOKEN_ID)


def test_inject_memory_rejects_a_batch_size_mismatch() -> None:
    """Memory tokens for a different batch size raise with both batch sizes named."""
    input_ids = torch.tensor([[MEMORY_TOKEN_ID, 1]])
    inputs_embeds = torch.randn(1, 2, HIDDEN_SIZE)
    memory_tokens = torch.randn(3, 1, HIDDEN_SIZE)
    with pytest.raises(ValueError, match="3 rows of memory tokens for 1"):
        inject_memory(inputs_embeds, memory_tokens, input_ids, MEMORY_TOKEN_ID)
