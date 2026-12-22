"""Disk persistence of ``MemoryCache``: save/load round trips and their effect on ``read_cache``."""

from pathlib import Path

import pytest
from safetensors.torch import load_file
import torch

from memorilla.memory import CACHE_FILE, MemoryCache, MemoryModule

EMBEDDING_DIM = 16
OUTPUT_DIM = 8
NUM_MEMORIES = 4
NUM_HEADS = 2
NUM_CROSS_ATTN_LAYERS = 2


def make_module() -> MemoryModule:
    """Build a small cacheable module with deterministic weights and no dropout."""
    torch.manual_seed(0)
    module = MemoryModule(
        embedding_dim=EMBEDDING_DIM,
        output_dim=OUTPUT_DIM,
        num_memories=NUM_MEMORIES,
        num_heads=NUM_HEADS,
        num_cross_attn_layers=NUM_CROSS_ATTN_LAYERS,
        dropout=0.0,
    )
    assert module.supports_cache
    return module.eval()


def make_cache(padding_mask: torch.Tensor | None) -> tuple[MemoryModule, MemoryCache, torch.Tensor]:
    """Write the cache of a fixed two-collection document batch."""
    module = make_module()
    torch.manual_seed(1)
    doc_embeds = torch.randn(2, 5, EMBEDDING_DIM)
    return module, module.write_cache(doc_embeds, padding_mask), doc_embeds


def test_save_load_roundtrip(tmp_path: Path) -> None:
    padding_mask = torch.zeros(2, 5, dtype=torch.bool)
    padding_mask[0, 3:] = True
    module, cache, _ = make_cache(padding_mask)

    directory = cache.save(tmp_path / "cache")
    assert directory == tmp_path / "cache"
    assert (directory / CACHE_FILE).is_file()

    loaded = MemoryCache.load(directory)
    assert len(loaded.layers) == len(cache.layers) == NUM_CROSS_ATTN_LAYERS
    for (keys, values), (saved_keys, saved_values) in zip(loaded.layers, cache.layers, strict=True):
        assert keys.dtype == saved_keys.dtype
        assert values.dtype == saved_values.dtype
        assert keys.shape == saved_keys.shape
        assert values.shape == saved_values.shape
        assert torch.equal(keys, saved_keys)
        assert torch.equal(values, saved_values)
    assert torch.equal(loaded.padding_mask, cache.padding_mask)
    assert loaded.nbytes == cache.nbytes

    from_file = MemoryCache.load(directory / CACHE_FILE)
    assert torch.equal(from_file.layers[0][0], cache.layers[0][0])
    assert torch.equal(from_file.padding_mask, cache.padding_mask)


def test_save_load_without_padding_mask(tmp_path: Path) -> None:
    module, cache, _ = make_cache(None)
    assert cache.padding_mask is None

    directory = cache.save(tmp_path)
    names = set(load_file(str(directory / CACHE_FILE)))
    assert names == {f"{kind}.{index}" for index in range(NUM_CROSS_ATTN_LAYERS) for kind in ("keys", "values")}

    loaded = MemoryCache.load(tmp_path)
    assert loaded.padding_mask is None
    assert loaded.nbytes == cache.nbytes


def test_read_cache_after_load(tmp_path: Path) -> None:
    padding_mask = torch.zeros(3, 6, dtype=torch.bool)
    padding_mask[0, 4:] = True
    module = make_module()
    torch.manual_seed(2)
    doc_embeds = torch.randn(3, 6, EMBEDDING_DIM)
    question_embeds = torch.randn(3, EMBEDDING_DIM)

    cache = module.write_cache(doc_embeds, padding_mask)
    loaded = MemoryCache.load(cache.save(tmp_path / "cache"))

    expected = module.read_cache(cache, question_embeds)
    actual = module.read_cache(loaded, question_embeds)
    assert torch.equal(actual, expected)


def test_load_missing_path(tmp_path: Path) -> None:
    missing = tmp_path / "absent"
    with pytest.raises(FileNotFoundError) as error:
        MemoryCache.load(missing)
    assert str(missing) in str(error.value)
