"""Tests for ``MemoryVLLM.from_pretrained`` and ``answer`` with fake engines; they run wherever vLLM is installed."""

import importlib
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import PreTrainedTokenizerFast

from memorilla.data import DEFAULT_SYSTEM_PROMPT, apply_chat_template, build_messages
from memorilla.memory import MemoryModule
from memorilla.paths import DEFAULT_DECODER, DEFAULT_ENCODER
from memorilla.utils import prepare_tokenizer
from tests.helpers import EMBEDDING_DIM, FakeEncoder, add_bos, build_tokenizer

HIDDEN_SIZE = 16
NUM_MEMORIES = 2
QUESTION = "what is the capital of france"
DOCUMENTS = ["paris is the capital", "france"]


class FakeEngine:
    """Stand-in for a vLLM decoder engine: records each request and answers it with a fixed text."""

    def __init__(self, text: str) -> None:
        """Store the answer.

        Args:
            text: Text returned for every request.
        """
        self.text = text
        self.requests: list[dict[str, torch.Tensor]] = []
        self.sampling: Any = None

    def generate(self, requests: list[dict[str, torch.Tensor]], sampling_params: Any, use_tqdm: bool) -> list[Any]:
        """Record the requests.

        Args:
            requests: Prompt-embedding requests.
            sampling_params: Sampling parameters.
            use_tqdm: Ignored.

        Returns:
            One output per request.
        """
        self.requests.extend(requests)
        self.sampling = sampling_params
        return [SimpleNamespace(outputs=[SimpleNamespace(text=self.text)]) for _ in requests]


@pytest.fixture
def vllm_module() -> ModuleType:
    """Import ``memorilla.vllm``, skipping the test where vLLM is not installed.

    Returns:
        The module.
    """
    pytest.importorskip("vllm")
    return importlib.import_module("memorilla.vllm")


def make_memory() -> MemoryModule:
    """Build a small module in evaluation mode.

    Returns:
        The module, seeded for reproducible weights.
    """
    torch.manual_seed(0)
    return MemoryModule(EMBEDDING_DIM, HIDDEN_SIZE, num_memories=NUM_MEMORIES, num_heads=2, dropout=0.0).eval()


def make_model(
    vllm_module: ModuleType,
    encoder: FakeEncoder | None,
    tokenizer: PreTrainedTokenizerFast | None = None,
    **memory_options: Any,
) -> Any:
    """Assemble a ``MemoryVLLM`` on CPU around fake engines, without starting vLLM.

    Args:
        vllm_module: The ``memorilla.vllm`` module.
        encoder: Embedding engine, or None.
        tokenizer: Decoder tokenizer; None uses the test tokenizer.
        **memory_options: Arguments of ``set_memory_options``.

    Returns:
        The model.
    """
    model = vllm_module.MemoryVLLM.__new__(vllm_module.MemoryVLLM)
    model.device = torch.device("cpu")
    model.memory = make_memory().to(torch.bfloat16)
    model.tokenizer = tokenizer or build_tokenizer()
    model.memory_token_id = prepare_tokenizer(model.tokenizer)
    # Zero token embeddings make the scattered memory tokens exact: 0 + (memory - 0) == memory.
    model.embed_tokens = nn.Embedding.from_pretrained(
        torch.zeros(len(model.tokenizer), HIDDEN_SIZE, dtype=torch.bfloat16)
    )
    model.engine = FakeEngine(" paris \n")
    model.encoder = encoder
    model.set_memory_options(**memory_options)
    return model


def sent_memory_tokens(model: Any) -> torch.Tensor:
    """Return the memory tokens of the last request the decoder received."""
    messages = build_messages(QUESTION, DEFAULT_SYSTEM_PROMPT, num_memories=NUM_MEMORIES)
    prompt = apply_chat_template(model.tokenizer, messages, add_generation_prompt=True)
    input_ids = model.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    return model.engine.requests[-1]["prompt_embeds"][input_ids == model.memory_token_id]


def test_answer_fills_the_memory_positions(vllm_module: ModuleType, fake_encoder: FakeEncoder) -> None:
    """``answer`` embeds the documents and the question, and sends the memory tokens in the prompt."""
    model = make_model(vllm_module, fake_encoder)
    assert model.answer(QUESTION, DOCUMENTS, max_new_tokens=8) == "paris"
    assert fake_encoder.calls[-1] == [*DOCUMENTS, QUESTION]

    messages = build_messages(QUESTION, DEFAULT_SYSTEM_PROMPT, num_memories=NUM_MEMORIES)
    prompt = apply_chat_template(model.tokenizer, messages, add_generation_prompt=True)
    input_ids = model.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    vectors = torch.from_numpy(np.stack([fake_encoder.vector(text) for text in [*DOCUMENTS, QUESTION]]))
    vectors = vectors.to(torch.float16).to(torch.bfloat16)  # the encoder's float16 output, cast like ``generate``
    with torch.inference_mode():
        memory_tokens = model.memory(vectors[None, :-1], torch.zeros(1, len(DOCUMENTS), dtype=torch.bool), vectors[-1:])

    (request,) = model.engine.requests
    assert request["prompt_embeds"].shape == (len(input_ids), HIDDEN_SIZE)
    assert torch.equal(request["prompt_embeds"][input_ids == model.memory_token_id], memory_tokens[0])
    assert model.engine.sampling.max_tokens == 8 and model.engine.sampling.temperature == 0.0


def test_answer_does_not_repeat_the_bos_token(vllm_module: ModuleType, fake_encoder: FakeEncoder) -> None:
    """With a tokenizer that adds BOS, ``answer`` sends only the BOS token of the chat template."""
    tokenizer = build_tokenizer()
    bos_id = add_bos(tokenizer)
    model = make_model(vllm_module, fake_encoder, tokenizer)
    # Mark BOS with ones; every other token embedding stays zero.
    model.embed_tokens.weight[bos_id] = 1.0
    assert model.answer(QUESTION, DOCUMENTS) == "paris"

    (request,) = model.engine.requests
    is_bos = (request["prompt_embeds"] == 1.0).all(dim=-1)
    assert is_bos[0] and is_bos.sum() == 1


def test_answer_needs_an_encoder(vllm_module: ModuleType) -> None:
    """A model built without an encoder cannot answer from document texts."""
    with pytest.raises(ValueError, match="encoder"):
        make_model(vllm_module, None).answer(QUESTION, DOCUMENTS)


def test_from_pretrained_loads_a_local_subfolder(
    vllm_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A local checkpoint folder is loaded without a download and handed to the decoder with the encoder."""
    make_memory().save(tmp_path / "pmv2")
    built: dict[str, Any] = {}
    monkeypatch.setattr(vllm_module, "load_encoder", lambda encoder, **kwargs: f"engine for {encoder}")
    monkeypatch.setattr(vllm_module, "snapshot_download", lambda **kwargs: pytest.fail("unexpected download"))
    monkeypatch.setattr(
        vllm_module.MemoryVLLM, "__init__", lambda self, *args, **kwargs: built.update(args=args, **kwargs)
    )

    vllm_module.MemoryVLLM.from_pretrained(tmp_path, "pmv2", max_model_len=4096)
    decoder, memory = built["args"]
    assert decoder == DEFAULT_DECODER and memory.num_memories == NUM_MEMORIES
    assert built["encoder"] == f"engine for {DEFAULT_ENCODER}" and built["max_model_len"] == 4096


def test_written_collection_answers_like_documents(vllm_module: ModuleType, fake_encoder: FakeEncoder) -> None:
    """A collection from ``write`` gives the same memory tokens as answering from the document texts."""
    model = make_model(vllm_module, fake_encoder)
    model.answer(QUESTION, DOCUMENTS)
    direct = sent_memory_tokens(model)

    start = len(fake_encoder.calls)
    collection = model.write(DOCUMENTS)
    assert model.answer(QUESTION, collection) == "paris"
    calls = fake_encoder.calls[start:]  # the documents once, then the question alone
    assert DOCUMENTS in calls and [QUESTION] in calls and [*DOCUMENTS, QUESTION] not in calls
    assert torch.equal(sent_memory_tokens(model), direct)


def test_memory_cache_matches_the_forward_pass(vllm_module: ModuleType, fake_encoder: FakeEncoder) -> None:
    """With ``memory_cache`` the memory tokens match the forward pass up to bfloat16 rounding."""
    model = make_model(vllm_module, fake_encoder)
    model.answer(QUESTION, DOCUMENTS)
    expected = sent_memory_tokens(model).float()

    model.set_memory_options(memory_cache=True, cache_dtype="float32")
    collection = model.write(DOCUMENTS)
    assert collection.cache is not None and collection.doc_embeds is None
    model.answer(QUESTION, collection)
    torch.testing.assert_close(sent_memory_tokens(model).float(), expected, rtol=0.02, atol=0.02)


def test_unknown_cache_dtype_is_refused(vllm_module: ModuleType) -> None:
    """Only the listed cache dtypes are accepted."""
    with pytest.raises(ValueError, match="cache_dtype"):
        make_model(vllm_module, None, cache_dtype="float8")
