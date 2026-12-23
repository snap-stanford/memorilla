"""Tests for ``evaluate_baselines.py``, covering ``--method precomputed`` and baseline regressions."""

import argparse
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

from datasets import Dataset
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

import evaluate_baselines as eb
from memorilla import benchmarks as bm
from memorilla import metrics as metrics_module
from memorilla import paths as paths_module
from memorilla.data import DOCUMENTS_COLUMN, load_split
from memorilla.embeddings import EmbeddingStore
from memorilla.metrics import METRICS_FILE, PREDICTIONS_FILE
from memorilla.paths import DEFAULT_ENCODER
from tests.helpers import CHAT_TEMPLATE, SPECIAL_TOKENS, WORDS, FakeEncoder, make_rows, write_split

_Q0, _Q1 = make_rows()[0]["question"], make_rows()[1]["question"]
_REQ_MSG = "--contexts is required with --method precomputed."
_ONLY_MSG = "--contexts is only valid with --method precomputed."
_RLEN = bm.RETRIEVAL_CONTEXT_LENGTH
_OUT_FILES = (eb.CONTEXT_FILE, PREDICTIONS_FILE, METRICS_FILE)


def ctx(benchmark: Any, row: Any, question: Any, contexts: Any, **extra: Any) -> dict[str, Any]:
    """Build one JSONL context record."""
    return {"benchmark": benchmark, "row": row, "question": question, "contexts": contexts, **extra}


def write_jsonl(path: Path, lines: list[str | dict[str, Any]], *, encoding: str = "utf-8") -> Path:
    """Write raw strings or JSON objects as lines to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = [line if isinstance(line, str) else json.dumps(line, ensure_ascii=False) for line in lines]
    path.write_text("\n".join(rendered) + ("\n" if rendered else ""), encoding=encoding)
    return path


def make_benchmark(
    name: str, config: str | None = None, scoring: str = bm.EXACT_MATCH, full_ctx: int = 8192, yarn: float | None = None
) -> bm.Benchmark:
    """Build a lightweight benchmark with a baseline protocol."""
    prompt = "You are a helpful assistant"
    metrics = (bm.ACCURACY,) if scoring == bm.CHOICE else (bm.EXACT_MATCH,)
    protocol = bm.BaselineProtocol(prompt, 16, full_ctx, " suffix", yarn)
    return bm.Benchmark(name, config or name, "test", prompt, 1024, 16, scoring, metrics, protocol)


def make_args(*, repo: Path | str = ".", **overrides: Any) -> argparse.Namespace:
    """Build an ``argparse.Namespace`` matching ``evaluate_baselines.parse_args``."""
    args = eb.parse_args(["--benchmark", "toy", "--method", eb.CLOSED_BOOK])
    args.method, args.top_k, args.decoder, args.cache_dir, args.output_dir = eb.PRECOMPUTED, 2, "fake", None, "out"
    args.data_repo = args.data_dir = str(repo)
    for key, value in overrides.items():
        setattr(args, key, str(value) if key in ("data_repo", "data_dir", "output_dir") else value)
    return args


def newline_tokenizer() -> PreTrainedTokenizerFast:
    """Build a word-level tokenizer that preserves ``\\n`` tokens so ``[""]`` differs from ``[]``."""
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS + WORDS + ["\n"])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    nl, sp = pre_tokenizers.Split("\n", "isolated"), pre_tokenizers.Split(" ", "removed")
    backend.pre_tokenizer = pre_tokenizers.Sequence([nl, sp])
    tok = PreTrainedTokenizerFast(tokenizer_object=backend, additional_special_tokens=SPECIAL_TOKENS[2:])
    tok.chat_template = CHAT_TEMPLATE
    return tok


def forbid(monkeypatch: pytest.MonkeyPatch, *attrs: str) -> None:
    """Fail the test if any listed attribute on ``evaluate_baselines`` is called."""
    for attr in attrs:
        monkeypatch.setattr(eb, attr, lambda *a, name=attr, **kw: pytest.fail(f"{name} must not run"))


def patch_runtime(
    mp: pytest.MonkeyPatch,
    bms: list[bm.Benchmark],
    tok: PreTrainedTokenizerFast,
    enc: FakeEncoder,
    resp: str = "Paris.<|im_end|>\n",
) -> tuple[list[Any], list[tuple[int, float | None]]]:
    """Patch vLLM, tokenizer, benchmarks and GPU cleanup for offline CPU ``main()`` runs."""
    fake_vllm = ModuleType("vllm")
    fake_vllm.SamplingParams = SimpleNamespace  # type: ignore[attr-defined]
    mp.setitem(sys.modules, "vllm", fake_vllm)
    mp.delenv(eb.VLLM_MULTIPROC_VARIABLE, raising=False)
    mp.delenv(eb.VLLM_ENGINE_VARIABLE, raising=False)
    calls, started = [], []

    def generate(requests: list[dict[str, Any]], sampling_params: Any) -> list[Any]:
        calls.append((list(requests), sampling_params))
        return [SimpleNamespace(outputs=[SimpleNamespace(text=resp)]) for _ in requests]

    def fake_start(args: argparse.Namespace, max_len: int, yarn: float | None) -> Any:
        started.append((max_len, yarn))
        os.environ[eb.VLLM_ENGINE_VARIABLE] = "1"
        return SimpleNamespace(generate=generate)

    mp.setattr(eb, "get_benchmarks", lambda name: list(bms))
    mp.setattr(eb.AutoTokenizer, "from_pretrained", classmethod(lambda cls, *a, **kw: tok))
    mp.setattr(eb, "start_engine", fake_start)
    mp.setattr(eb, "release_gpu_memory", lambda: None)
    mp.setattr(metrics_module, "load_encoder", lambda *a, **kw: enc)
    return calls, started


def test_parse_args_cli_validation_labels_and_window(capsys: pytest.CaptureFixture[str]) -> None:
    """CLI accepts valid invocations, rejects invalid ``--contexts`` pairs and sets ``precomputed`` label/window."""
    pre = eb.parse_args(["--benchmark", "pubmedqa", "--method", "precomputed", "--contexts", "ctx.jsonl"])
    assert pre.method == eb.PRECOMPUTED and pre.contexts == "ctx.jsonl"
    assert all(eb.parse_args(["--benchmark", "pubmedqa", "--method", m]).contexts is None for m in eb.METHODS[:3])
    assert [eb.method_label(m, 7) for m in eb.METHODS] == ["closed_book", "rag_top7", "full_context", "precomputed"]
    for name in ("pv4", "triviaqa", "pubmedqa"):
        assert eb.context_window(bm.BENCHMARKS[name], eb.PRECOMPUTED) == (_RLEN, None)
    for method, extra, msg in [
        ("precomputed", [], _REQ_MSG),
        ("precomputed", ["--contexts", "  "], _REQ_MSG),
        ("closed_book", ["--contexts", "c.jsonl"], _ONLY_MSG),
        ("rag", ["--contexts", ""], _ONLY_MSG),
        ("full_context", ["--contexts", "c.jsonl"], _ONLY_MSG),
    ]:
        with pytest.raises(SystemExit) as exc_info:
            eb.parse_args(["--benchmark", "pubmedqa", "--method", method, *extra])
        assert exc_info.value.code == 2 and msg in capsys.readouterr().err


def test_programmatic_namespace_validation(
    tokenizer: PreTrainedTokenizerFast, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Namespaces without ``contexts`` stay compatible for existing methods; invalid pairs fail before I/O."""
    write_split(tmp_path, "toy", "test", make_rows())
    bench = make_benchmark("toy")
    delattr(cb_args := make_args(method=eb.CLOSED_BOOK, repo=tmp_path), "contexts")
    assert len(eb.prepare_prompts(bench, cb_args, tokenizer).prompts) == 3
    forbid(monkeypatch, "ensure_data")
    delattr(pre_missing := make_args(method=eb.PRECOMPUTED), "contexts")
    for bad_args, pattern in [
        (pre_missing, "required"),
        (make_args(method=eb.CLOSED_BOOK, contexts="c.jsonl"), "only valid"),
        (make_args(method="unknown"), "Unknown method"),
    ]:
        with pytest.raises(ValueError, match=pattern):
            eb.prepare_prompts(bench, bad_args, tokenizer)


def test_load_contexts_happy_path_bom_tilde_and_empty_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reorders by row, handles UTF-8 BOM, blank lines, extra benchmarks, ``~`` expansion and empty splits."""
    monkeypatch.setenv("HOME", str(tmp_path))
    rows = make_rows()
    recs = [
        "",
        "  \t ",
        ctx("other", 99, "ignored", ["x"]),
        ctx("other", 99, "dup in unrequested", []),
        ctx("bench_a", 2, rows[2]["question"], [], score=0.9),
        ctx("bench_a", 0, rows[0]["question"], ["doc_z", "doc_a"]),
        ctx("bench_a", 1, rows[1]["question"], [""]),
    ]
    jsonl = write_jsonl(tmp_path / "contexts.jsonl", recs, encoding="utf-8-sig")
    assert eb.load_contexts("~/contexts.jsonl", "bench_a", Dataset.from_list(rows)) == [["doc_z", "doc_a"], [""], []]
    empty_ds = Dataset.from_dict({"question": []})
    assert eb.load_contexts(jsonl, "empty", empty_ds) == []
    with pytest.raises(ValueError, match=r":5:.*row 2.*out of range"):
        eb.load_contexts(jsonl, "bench_a", empty_ds)


@pytest.mark.parametrize(
    ("entry", "pattern"),
    [
        ("{not valid json", r":2:.*invalid JSON"),
        ('["list"]', r":2:.*object"),
        ({"benchmark": "bench"}, r":2:.*contexts.*question.*row"),
        (ctx("  ", 0, "q", []), r":2:.*benchmark"),
        (ctx(42, 0, "q", []), r":2:.*benchmark"),
        (ctx("bench", True, "q", []), r":2:.*row"),
        (ctx("bench", 1.0, "q", []), r":2:.*row"),
        (ctx("bench", -1, "q", []), r":2:.*row"),
        (ctx("bench", 0, None, []), r":2:.*question"),
        (ctx("bench", 0, "q", "doc"), r":2:.*contexts"),
        (ctx("bench", 0, "q", ["ok", 7]), r":2:.*contexts\[1\]"),
        (ctx("other", 0, "q", [123]), r":2:.*contexts\[0\]"),
    ],
)
def test_load_contexts_schema_and_type_errors(tmp_path: Path, entry: str | dict[str, Any], pattern: str) -> None:
    """Every malformed JSON/schema/type branch fails with path and 1-based line number."""
    jsonl = write_jsonl(tmp_path / "bad.jsonl", [ctx("bench", 0, _Q0, []), entry])
    with pytest.raises(ValueError, match=pattern) as exc_info:
        eb.load_contexts(jsonl, "bench", Dataset.from_list(make_rows()[:1]))
    if entry == "{not valid json":
        assert isinstance(exc_info.value.__cause__, json.JSONDecodeError)


def test_load_contexts_file_and_alignment_errors(tmp_path: Path) -> None:
    """File errors, bounds, duplicates, strict/long question mismatch, typos and missing-row caps fail clearly."""
    ds2 = Dataset.from_list(make_rows()[:2])
    with pytest.raises(FileNotFoundError, match="missing.jsonl"):
        eb.load_contexts(tmp_path / "missing.jsonl", "bench", ds2)
    (directory := tmp_path / "a_dir").mkdir()
    with pytest.raises(IsADirectoryError, match="a_dir"):
        eb.load_contexts(directory, "bench", ds2)
    (bad_utf8 := tmp_path / "binary.jsonl").write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ValueError, match=r"binary\.jsonl.*UTF-8") as utf_exc:
        eb.load_contexts(bad_utf8, "bench", ds2)
    assert isinstance(utf_exc.value.__cause__, UnicodeDecodeError)
    dup = [ctx("bench", 0, _Q0, ["a"]), ctx("bench", 1, _Q1, ["b"]), ctx("bench", 0, _Q0, ["c"])]
    typo = [ctx("TriviaQA", 0, _Q0, []), ctx("TriviaQA", 1, _Q1, [])]
    for name, bench, lines, pattern in [
        ("oor", "bench", [ctx("bench", 0, _Q0, []), ctx("bench", 2, "x", [])], r":2:.*row 2.*bench.*2"),
        ("dup", "bench", dup, r":3:.*bench.*row 0.*line 1"),
        ("ws", "bench", [ctx("bench", 0, _Q0.strip(), [])], r":1:.*question mismatch.*bench.*row 0"),
        ("empty", "bench", [], r"empty\.jsonl.*bench.*missing 2 of 2 rows \(missing rows: 0, 1\)\."),
        ("typo", "triviaqa", typo, r"missing 2 of 2 rows.*\(file contains benchmarks: TriviaQA\)\."),
    ]:
        with pytest.raises(ValueError, match=pattern):
            eb.load_contexts(write_jsonl(tmp_path / f"{name}.jsonl", lines), bench, ds2)
    ds8 = Dataset.from_dict({"question": [f"q{i}" for i in range(8)]})
    for n, pat in [
        (1, r"missing 7 of 8 rows \(missing rows: 1, 2, 3, 4, 5, \.\.\.\)\."),
        (3, r"missing 5 of 8 rows \(missing rows: 3, 4, 5, 6, 7\)\."),
    ]:
        path = write_jsonl(tmp_path / f"p{n}.jsonl", [ctx("bench", i, f"q{i}", []) for i in range(n)])
        with pytest.raises(ValueError, match=pat):
            eb.load_contexts(path, "bench", ds8)
    long_path = write_jsonl(tmp_path / "long.jsonl", [ctx("bench", 0, "b" * 500 + "END_GOT", [])])
    with pytest.raises(ValueError, match="question mismatch") as exc_info:
        eb.load_contexts(long_path, "bench", Dataset.from_dict({"question": ["a" * 500 + "END_EXP"]}))
    msg = str(exc_info.value)
    assert "..." in msg and "END_EXP" not in msg and "END_GOT" not in msg and len(msg) < 600


def test_prepare_prompts_precomputed_parity_and_empty_string_doc(data_repo: Path, tmp_path: Path) -> None:
    """Matches RAG bit-for-bit, ``[]`` matches closed-book, and ``[""]`` produces distinct prompt ids from ``[]``."""
    tok, benchmark = newline_tokenizer(), make_benchmark("toy", scoring=bm.CHOICE)
    rag_set = eb.prepare_prompts(benchmark, make_args(method=eb.RAG, repo=data_repo), tok)
    cb_set = eb.prepare_prompts(benchmark, make_args(method=eb.CLOSED_BOOK, repo=data_repo), tok)
    dataset = load_split("toy", "test", data_repo)
    retrieved = eb.retrieve(dataset, EmbeddingStore("toy", "test", root=data_repo, encoder=DEFAULT_ENCODER), top_k=2)

    def run_pre(name: str, docs: list[list[str]]) -> eb.PromptSet:
        recs = [ctx("toy", i, str(q), d) for i, (q, d) in enumerate(zip(dataset["question"], docs, strict=True))]
        args = make_args(contexts=str(write_jsonl(tmp_path / name, recs)), repo=data_repo)
        return eb.prepare_prompts(benchmark, args, tok)

    rag_pre, empty_pre = run_pre("rag.jsonl", retrieved), run_pre("empty.jsonl", [[] for _ in range(len(dataset))])
    blank_doc_pre = run_pre("blank_doc.jsonl", [[""] for _ in range(len(dataset))])
    assert rag_pre.prompts == rag_set.prompts and rag_pre.context == rag_set.context
    assert (rag_pre.max_model_len, rag_pre.yarn_factor) == (_RLEN, None)
    assert empty_pre.prompts == cb_set.prompts and empty_pre.context == cb_set.context
    assert blank_doc_pre.prompts != empty_pre.prompts and eb.user_message([""], "q", " s") == "\n\nq s"


def test_prepare_prompts_precomputed_skips_documents_embeddings_and_truncates(
    tmp_path: Path, tokenizer: PreTrainedTokenizerFast, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Works without a ``documents`` column or embeddings and front-truncates over-long prompts."""
    repo = tmp_path / "repo"
    rows = [{k: r[k] for k in ("collection_id", "question", "answer")} for r in make_rows()[:2]]
    write_split(repo, "nodocs", "test", rows, encoder=None)
    forbid(monkeypatch, "ensure_embeddings", "load_split_with_embeddings")
    monkeypatch.setattr(eb, "RETRIEVAL_CONTEXT_LENGTH", 68)  # 68 - 16 - 32 = 20-token budget
    recs = [ctx("nodocs", 0, _Q0, [" ".join(["paris"] * 30)]), ctx("nodocs", 1, _Q1, ["shakespeare"])]
    args = make_args(benchmark="nodocs", contexts=str(write_jsonl(tmp_path / "ctx.jsonl", recs)), repo=repo)
    ps = eb.prepare_prompts(make_benchmark("nodocs"), args, tokenizer)
    c = ps.context
    assert not (repo / "embeddings").exists() and DOCUMENTS_COLUMN not in ps.dataset.column_names
    assert (len(ps.prompts[0]), c["max_input_tokens"], c["num_truncated"], c["fit_rate"]) == (20, 20, 1, 50.0)
    assert c["tokens_dropped"] > 0 and "shakespeare" in tokenizer.decode(ps.prompts[1])
    tail = tokenizer.decode(ps.prompts[0])
    assert "capital of france" in tail and tail.strip().endswith("assistant")


def test_main_precomputed_end_to_end_multi_benchmark_and_memorilla_home(
    tmp_path: Path, tokenizer: PreTrainedTokenizerFast, fake_encoder: FakeEncoder, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative ``--contexts`` respects ``MEMORILLA_HOME``; multi-benchmark shares one engine and writes all outputs."""
    home, repo, rows = tmp_path / "home", tmp_path / "repo", make_rows()
    write_split(repo, "bench_em", "test", rows)
    write_split(repo, "bench_ch", "test", rows[:2])
    recs = [
        ctx("bench_ch", 1, _Q1, ["hamlet"]),
        ctx("bench_em", 0, _Q0, ["france", "paris"]),
        ctx("bench_ch", 0, _Q0, ["paris"]),
        ctx("bench_em", 1, _Q1, ["shakespeare"]),
        ctx("bench_em", 2, rows[2]["question"], []),
    ]
    write_jsonl(home / "contexts.jsonl", recs)
    monkeypatch.setattr(paths_module, "HOME", home)
    bms = [make_benchmark("bench_em", scoring=bm.EXACT_MATCH), make_benchmark("bench_ch", scoring=bm.CHOICE)]
    calls, started = patch_runtime(monkeypatch, bms, tokenizer, fake_encoder)
    eb.main(make_args(benchmark="all", contexts="contexts.jsonl", repo=repo, output_dir="rel_results"))
    assert started == [(_RLEN, None)] and eb.VLLM_ENGINE_VARIABLE not in os.environ
    requests, sampling = calls[0]
    p0 = tokenizer.decode(requests[0]["prompt_token_ids"])
    assert len(requests) == 3 and sampling.temperature == 0.0 and p0.index("france") < p0.index("paris")
    assert "shakespeare" in tokenizer.decode(requests[1]["prompt_token_ids"])
    em_dir, ch_dir = home / "rel_results/precomputed/bench_em", home / "rel_results/precomputed/bench_ch"
    assert json.loads((em_dir / eb.CONTEXT_FILE).read_text())["fit_rate"] == 100.0
    assert json.loads((em_dir / METRICS_FILE).read_text()) == {bm.EXACT_MATCH: 66.67, "num_examples": 3}
    preds = [json.loads(ln)["prediction"] for ln in (em_dir / PREDICTIONS_FILE).read_text().splitlines()]
    assert preds == ["Paris."] * 3 and all((ch_dir / f).exists() for f in _OUT_FILES)


def test_main_precomputed_fail_fast_zero_side_effects(
    tmp_path: Path, tokenizer: PreTrainedTokenizerFast, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing file fails before tokenizer/data; invalid content fails before vLLM/``output_dir``."""
    repo, out_root = tmp_path / "repo", tmp_path / "never_created"
    write_split(repo, "toy", "test", make_rows()[:1])
    monkeypatch.delenv(eb.VLLM_MULTIPROC_VARIABLE, raising=False)
    forbid(monkeypatch, "start_engine", "score_predictions")
    with monkeypatch.context() as mp:
        forbid(mp, "get_benchmarks", "ensure_data")
        mp.setattr(eb.AutoTokenizer, "from_pretrained", classmethod(lambda *a, **kw: pytest.fail("no tok")))
        with pytest.raises(FileNotFoundError):
            eb.main(make_args(contexts=str(tmp_path / "missing.jsonl"), repo=repo, output_dir=out_root))
    monkeypatch.setattr(eb, "get_benchmarks", lambda name: [make_benchmark("toy")])
    monkeypatch.setattr(eb.AutoTokenizer, "from_pretrained", classmethod(lambda *a, **kw: tokenizer))
    bad = write_jsonl(tmp_path / "bad.jsonl", [ctx("toy", 0, "wrong", [])])
    with pytest.raises(ValueError):
        eb.main(make_args(contexts=str(bad), repo=repo, output_dir=out_root))
    assert not out_root.exists()


def test_main_regression_existing_methods(
    data_repo: Path,
    tmp_path: Path,
    tokenizer: PreTrainedTokenizerFast,
    fake_encoder: FakeEncoder,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing methods share engines per window and produce ``context.json``, predictions and metrics."""
    bms = [make_benchmark(n, config="toy", scoring=bm.CHOICE, full_ctx=65_536, yarn=2.0) for n in ("toy_a", "toy_b")]
    for method, folder, window in [
        (eb.CLOSED_BOOK, "closed_book", (_RLEN, None)),
        (eb.RAG, "rag_top2", (_RLEN, None)),
        (eb.FULL_CONTEXT, "full_context", (65_536, 2.0)),
    ]:
        _, started = patch_runtime(monkeypatch, bms, tokenizer, fake_encoder, "paris")
        eb.main(make_args(benchmark="all", method=method, top_k=2, repo=data_repo, output_dir=tmp_path / folder))
        assert started == [window]
        assert all((tmp_path / folder / folder / name / f).exists() for name in ("toy_a", "toy_b") for f in _OUT_FILES)
