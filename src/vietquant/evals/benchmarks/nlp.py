"""Financial NLP benchmarks: the FinBen (PIXIU / FLARE) tasks and a Vietnamese sentiment set.

==========================  =====================================  ===========
id                          task                                   scorer
==========================  =====================================  ===========
``finben-fpb``              Financial PhraseBank sentiment         ``label``
``finben-fiqasa``           FiQA sentiment                         ``label``
``finben-headlines``        gold-news headline questions (yes/no)  ``label``
``finben-fomc``             hawkish / dovish / neutral             ``label``
``finben-german``           German credit risk (good / bad)        ``label``
``finben-australian``       Australian credit risk                 ``label``
``finben-sm-acl``           ACL18 stock movement (rise / fall)     ``label``
``finben-sm-cikm``          CIKM18 stock movement                  ``label``
``finben-ner``              entities in SEC filings                ``ner_f1``
``finben-finred``           relation triples                       ``ner_f1``
``finben-ectsum``           extractive earnings-call summary       ``rouge``
``vi-banking-sentiment``    Vietnamese banking news sentiment      ``label``
==========================  =====================================  ===========

The ``TheFinAI/en-*`` sets are gated: accept the terms on each dataset page and set ``HF_TOKEN``
before ``fetch``. They are parquet files, read with ``pyarrow`` (extra ``vietquant[data]``);
``en-fomc`` is not gated. Every row has ``id``, ``query`` (FinBen's own prompt, ending in
``Answer:``), ``answer`` and, for classification, ``choices`` (the label set) and ``gold`` (the
index of the right one). The prompt is kept as FinBen wrote it; the system message only adds the
answer format.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from vietquant.evals import ner, rouge  # noqa: F401  (register "ner_f1" and "rouge")
from vietquant.evals.benchmarks._tabular import (
    UniqueIds,
    field,
    messages,
    read_rows,
    require_file,
    rows_file,
)
from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Source, Target

__all__ = ["ADAPTERS", "SPECS"]

_SYSTEM_LABEL = (
    "You are a careful financial analyst. Follow the instruction of the user, then end with one "
    "line that starts with 'Final answer:' followed by only the label, written as the options "
    "of the instruction spell it."
)
_SYSTEM_NER = (
    "You are a careful financial analyst. Follow the instruction of the user, then end with the "
    "line 'Final answer:' followed by the entities, one per line, each as `entity name, TYPE`. "
    "Write nothing after the list."
)
_SYSTEM_TRIPLES = (
    "You are a careful financial analyst. Follow the instruction of the user, then end with the "
    "line 'Final answer:' followed by the triples, one per line, each as "
    "`head ; tail ; relation`. Write nothing after the list."
)
_SYSTEM_SUMMARY = (
    "You are a careful financial analyst. Select the sentences of the article that belong in "
    "its summary. End with the line 'Final answer:' followed by the selected sentences copied "
    "verbatim, one per line, in article order."
)
_SYSTEM_VI_SENTIMENT = (
    "Bạn là chuyên gia phân tích tin tức ngân hàng. Hãy suy nghĩ rồi kết thúc bằng một dòng "
    "'Final answer:' theo sau là duy nhất một nhãn: positive, negative hoặc neutral."
)

_TRAILING_ANSWER = re.compile(r"\s*Answer:\s*$")


def _spec(
    task: str,
    repo: str,
    revision: str,
    parquet: str,
    *,
    title: str,
    license: str,
    description: str,
    scorer: str,
    metric: str,
    gated: bool = True,
    commercial: bool = True,
    tags: tuple[str, ...] = (),
    paper: str = "arXiv:2402.12659",
    year: int = 2024,
    tier: str = "extended",
    train_splits: tuple[str, ...] = (),
) -> BenchmarkSpec:
    return BenchmarkSpec(
        id=f"finben-{task}",
        title=title,
        domain="finance",
        family="nlp",
        tier=tier,
        languages=("en",),
        license=license,
        paper=paper,
        year=year,
        sources=(Source("hf", repo, revision, (parquet,)),),
        eval_split="test",
        metric=metric,
        description=description
        + (" Gated: accept the terms on the dataset page and set HF_TOKEN. " if gated else " ")
        + "Parquet: reading it needs pyarrow (pip install 'vietquant[data]').",
        train_splits=train_splits,
        gated=gated,
        commercial=commercial,
        scorer=scorer,
        homepage=f"https://huggingface.co/datasets/{repo}",
        tags=("finben", *tags),
    )


def _only_test(benchmark: str, split: str) -> None:
    if split != "test":
        raise EvalError(f"{benchmark} has the split test only; got {split!r}")


def _parquet_path(spec: BenchmarkSpec) -> str:
    return spec.sources[0].paths[0]


# ---------------------------------------------------------------------- classification

_CLASSIFICATION = {
    "fpb": _spec(
        "fpb",
        "TheFinAI/en-fpb",
        "4cbb9a8cfc1ff2c99796c35d2048180a8116d0ec",
        "test-00000-of-00001-8bd1e21c671fb670.parquet",
        title="FinBen FPB (Financial PhraseBank sentiment)",
        license="CC-BY-SA-3.0",
        description=(
            "Sentences of financial news labelled positive, negative or neutral by "
            "finance experts (the FinBen test split)."
        ),
        scorer="label",
        metric="accuracy (the report adds macro-F1 and MCC)",
        tags=("sentiment", "classification"),
        tier="core",
    ),
    "fiqasa": _spec(
        "fiqasa",
        "TheFinAI/en-fiqasa",
        "0f6a6f83397d5c94443ada27067f5259cacd8024",
        "data/test-00000-of-00001-faca082021057ac8.parquet",
        title="FinBen FiQA-SA (financial microblog and headline sentiment)",
        license="other (public FiQA 2018 challenge data)",
        description="235 test posts and headlines labelled positive, negative or neutral.",
        scorer="label",
        metric="accuracy (the report adds macro-F1 and MCC)",
        tags=("sentiment", "classification"),
        tier="core",
    ),
    "headlines": _spec(
        "headlines",
        "TheFinAI/en-headlines",
        "92e5d595baa0f9ff0bf6ad2bd8c4bb1e5917576f",
        "data/test-00000-of-00001-2a1cddfd1b6bd5cb.parquet",
        title="FinBen Headlines (gold-market news questions)",
        license="CC-BY-SA-3.0",
        description=(
            "20,547 yes/no questions about gold-market news headlines (price mentioned, "
            "direction up or down, past or future, and so on), one row per headline and "
            "question type."
        ),
        scorer="label",
        metric="accuracy (the report adds macro-F1 and MCC)",
        tags=("classification", "news"),
    ),
    "fomc": _spec(
        "fomc",
        "TheFinAI/en-fomc",
        "e1f823e0e71556d0a2c1206b71310e564cae8dd4",
        "data/test-00000-of-00001-1a50d91ca86f96cd.parquet",
        title="FinBen FOMC (hawkish, dovish or neutral)",
        license="CC-BY-NC-4.0",
        description=(
            "496 sentences of Federal Reserve communications classified by monetary-policy "
            "stance. Not gated."
        ),
        scorer="label",
        metric="accuracy (the report adds macro-F1 and MCC)",
        gated=False,
        commercial=False,
        tags=("central-bank", "classification"),
        paper="arXiv:2305.07972",
        year=2023,
        tier="core",
    ),
    "german": _spec(
        "german",
        "TheFinAI/en-german",
        "4775ac0e8c447f8f17db0a920827b397882a26d2",
        "data/test-00000-of-00001-3c24c3e9154bed6a.parquet",
        title="FinBen German credit (good or bad risk)",
        license="CC-BY-4.0",
        description=(
            "200 test applicants of the UCI Statlog German credit data described in text; "
            "classify credit risk as good or bad."
        ),
        scorer="label",
        metric="accuracy (the report adds macro-F1 and MCC; MCC matters, the data is skewed)",
        tags=("credit", "classification"),
    ),
    "australian": _spec(
        "australian",
        "TheFinAI/en-australian",
        "1396ba038d5e8a3b5837fcf6abc4ba9804409192",
        "data/test-00000-of-00001-8b709bc41bab453d.parquet",
        title="FinBen Australian credit (good or bad risk)",
        license="CC-BY-4.0",
        description=(
            "139 test applicants of the UCI Statlog Australian credit data described in text."
        ),
        scorer="label",
        metric="accuracy (the report adds macro-F1 and MCC)",
        tags=("credit", "classification"),
    ),
    "sm-acl": _spec(
        "sm-acl",
        "TheFinAI/en-sm-acl",
        "54e780dd92ada10e02b5af35486b1a7636a2f065",
        "data/test-00000-of-00001-9e63b9de85b2453a.parquet",
        title="FinBen ACL18 stock movement (rise or fall)",
        license="MIT",
        description=(
            "3,720 test cases: a stock's prices and tweets of the previous days, predict the "
            "movement of the next day. Close to a coin flip for any model; read it with MCC."
        ),
        scorer="label",
        metric="accuracy (the report adds macro-F1 and MCC)",
        tags=("stock-movement", "classification"),
        paper="ACL 2018 (Xu and Cohen)",
        year=2018,
    ),
    "sm-cikm": _spec(
        "sm-cikm",
        "TheFinAI/en-sm-cikm",
        "e206227e1c27502c83255733f6ff68da0f2c160a",
        "data/test-00000-of-00001-e1663a0932037903.parquet",
        title="FinBen CIKM18 stock movement (rise or fall)",
        license="other (CIKM 2018 data)",
        description="1,143 test cases of the CIKM18 stock movement set; read it with MCC.",
        scorer="label",
        metric="accuracy (the report adds macro-F1 and MCC)",
        tags=("stock-movement", "classification"),
        paper="CIKM 2018 (Wu et al.)",
        year=2018,
    ),
}


def _label_adapter(task: str) -> Callable[[Path, str], Iterator[EvalItem]]:
    spec = _CLASSIFICATION[task]

    def adapter(raw_dir: Path, split: str) -> Iterator[EvalItem]:
        _only_test(spec.id, split)
        uid = UniqueIds(spec.id)
        for number, row in enumerate(read_rows(require_file(raw_dir, _parquet_path(spec)))):
            where = f"{spec.id} row {number}"
            query = _TRAILING_ANSWER.sub("", str(field(row, "query"))).strip()
            options = [str(c) for c in field(row, "choices")]
            gold = field(row, "gold")
            if not isinstance(gold, int) or not 0 <= gold < len(options):
                raise EvalError(f"{where}: gold {gold!r} is not an index into {options}")
            iid = uid(row.get("id"), query)
            yield EvalItem(
                id=iid,
                benchmark=spec.id,
                split=split,
                messages=messages(_SYSTEM_LABEL, query),
                target=Target("label", options[gold], options=tuple(options)),
                group=iid,
                lang="en",
                meta={
                    "question": str(row.get("text") or query),
                    "row_id": str(row.get("id", "")),
                    **_extra(row),
                },
            )

    return adapter


def _extra(row: dict[str, Any]) -> dict[str, Any]:
    return {"label_type": str(row["label_type"])} if row.get("label_type") else {}


# ---------------------------------------------------------------------- NER, relations, summary

_NER = _spec(
    "ner",
    "TheFinAI/en-ner",
    "1c4f2df8530c2ee73107a4510048172dafe91c8b",
    "data/test-00000-of-00001-440604057ec20623.parquet",
    title="FinBen NER (persons, organisations and locations in SEC filings)",
    license="CC-BY-SA-3.0",
    description=(
        "98 test sentences from US SEC loan agreements; list each PER, ORG and LOC entity as "
        "`name, TYPE`. Scored as entity-level F1 (an entity counts when name and type match "
        "exactly, as with seqeval); the per-item `detail` holds tp, fp and fn for micro-averaging."
    ),
    scorer="ner_f1",
    metric="entity-level F1",
    tags=("ner", "extraction"),
    tier="core",
)
_FINRED = _spec(
    "finred",
    "TheFinAI/en-finred",
    "af34b2c8c3cc4bae61eee23cfaf0f0783eb800b2",
    "data/test-00000-of-00001-136bfc312f5271da.parquet",
    title="FinBen FinRED (relation extraction)",
    license="other (FinRED)",
    description=(
        "1,068 test sentences; list each `head ; tail ; relation` triple among 29 relations "
        "(owner_of, subsidiary, employer, ...). Scored as exact triple F1 per sentence."
    ),
    scorer="ner_f1",
    metric="triple-level F1",
    tags=("relation-extraction", "extraction"),
    paper="arXiv:2306.03736",
    year=2022,
)
_ECTSUM = _spec(
    "ectsum",
    "TheFinAI/en-ectsum",
    "0ba83b65f6b362f161ef2c7191bb96c0b76e0fa7",
    "data/test-00000-of-00001-8ef60b4155c29bac.parquet",
    title="FinBen ECTSum (earnings-call extractive summary)",
    license="other (ECTSum)",
    description=(
        "495 earnings-call transcripts. FinBen asks for a 0/1 flag per sentence; here the "
        "model copies the sentences it selects and the score is ROUGE (mean of ROUGE-1, "
        "ROUGE-2 and ROUGE-L F) against the gold-flagged sentences, the same comparison with "
        "the selection written out. ROUGE is computed without stemming (see "
        "`vietquant.evals.rouge`). Prompts are long."
    ),
    scorer="rouge",
    metric="ROUGE-1/2/L F (mean)",
    tags=("summarization", "long-context"),
    paper="arXiv:2210.12467",
    year=2022,
)


def _ner(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _only_test("finben-ner", split)
    uid = UniqueIds("finben-ner")
    for number, row in enumerate(read_rows(require_file(raw_dir, _parquet_path(_NER)))):
        query = _TRAILING_ANSWER.sub("", str(field(row, "query"))).strip()
        gold = [list(pair) for pair in ner.parse_entities(str(row.get("answer") or ""))]
        iid = uid(query)
        yield EvalItem(
            id=iid,
            benchmark="finben-ner",
            split=split,
            messages=messages(_SYSTEM_NER, query),
            target=Target("ner_f1", gold),
            group=iid,
            lang="en",
            meta={"question": str(row.get("text") or query), "row": number},
        )


def _finred(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _only_test("finben-finred", split)
    uid = UniqueIds("finben-finred")
    for row in read_rows(require_file(raw_dir, _parquet_path(_FINRED))):
        query = _TRAILING_ANSWER.sub("", str(field(row, "query"))).strip()
        triples = row.get("label") or str(row.get("answer") or "").splitlines()
        gold = [list(pair) for pair in ner.parse_triples("\n".join(str(t) for t in triples))]
        iid = uid(row.get("id"), query)
        yield EvalItem(
            id=iid,
            benchmark="finben-finred",
            split=split,
            messages=messages(_SYSTEM_TRIPLES, query),
            target=Target("ner_f1", gold, meta={"format": "triples"}),
            group=iid,
            lang="en",
            meta={"question": str(row.get("text") or query), "row_id": str(row.get("id", ""))},
        )


def _ectsum(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _only_test("finben-ectsum", split)
    uid = UniqueIds("finben-ectsum")
    for number, row in enumerate(read_rows(require_file(raw_dir, _parquet_path(_ECTSUM)))):
        where = f"finben-ectsum row {number}"
        sentences = str(field(row, "text")).split("\n")
        flags = [int(f) for f in field(row, "label")]
        if len(flags) != len(sentences):
            raise EvalError(f"{where}: {len(flags)} flags for {len(sentences)} sentences")
        reference = "\n".join(s for s, f in zip(sentences, flags, strict=True) if f)
        iid = uid(row.get("id"), sentences[0])
        user = (
            "Given the following article, select the sentences that should be included in the "
            "final summary. The article's sentences are separated by line breaks.\n\n"
            + "\n".join(sentences)
        )
        yield EvalItem(
            id=iid,
            benchmark="finben-ectsum",
            split=split,
            messages=messages(_SYSTEM_SUMMARY, user),
            target=Target("rouge", reference, meta={"metric": "mean"}),
            group=iid,
            lang="en",
            meta={
                "question": "\n".join(sentences),
                "row_id": str(row.get("id", "")),
                "sentences": len(sentences),
            },
        )


# ---------------------------------------------------------------------- Vietnamese sentiment

_VI_SENTIMENT_REV = "0473c9dc33c9f0ccfa53e663fcc098cc4b23c07d"
_VI_LABELS = (
    "negative",
    "positive",
    "neutral",
)  # label 0, 1, 2 (matches tieu_cuc, tich_cuc, trung_lap)

_VI_SENTIMENT = BenchmarkSpec(
    id="vi-banking-sentiment",
    title="Vietnamese banking news sentiment",
    domain="finance",
    family="nlp",
    tier="extended",
    languages=("vi",),
    license="unspecified (no licence on the dataset card)",
    paper="",
    year=2025,
    sources=(
        Source(
            "hf_rows",
            "iaiuet/banking_sentiment_vietnamese",
            _VI_SENTIMENT_REV,
            config="default",
            split="test",
        ),
    ),
    eval_split="test",
    metric="accuracy (the report adds macro-F1 and MCC)",
    description=(
        "2,000 test paragraphs of Vietnamese banking news, labelled negative, positive or "
        "neutral and tagged with a topic (non-performing loans, liquidity, deposits, ...). The "
        "integer label follows the three flag columns of the dataset (label 0 = `tieu_cuc`, "
        "1 = `tich_cuc`, 2 = `trung_lap`), which this adapter checks on every row. No licence "
        "is stated, so it is treated as non-commercial."
    ),
    commercial=False,
    scorer="label",
    homepage="https://huggingface.co/datasets/iaiuet/banking_sentiment_vietnamese",
    tags=("sentiment", "classification", "vietnamese", "vn"),
)


def _vi_sentiment(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _only_test("vi-banking-sentiment", split)
    uid = UniqueIds("vi-banking-sentiment")
    flags = ("tieu_cuc", "tich_cuc", "trung_lap")
    for row in read_rows(rows_file(raw_dir, "default", "test")):
        label = field(row, "label")
        if label not in (0, 1, 2):
            raise EvalError(f"vi-banking-sentiment: label {label!r} is not 0, 1 or 2")
        marked = [i for i, name in enumerate(flags) if str(row.get(name)).strip().lower() == "x"]
        if marked and marked != [label]:
            raise EvalError(
                f"vi-banking-sentiment paragraph {row.get('id_paragraph')}: "
                f"label {label} disagrees with the flag columns"
            )
        text = str(field(row, "text_paragraph")).strip()
        iid = uid(row.get("id_paragraph"), text)
        user = (
            f"Đoạn tin ngân hàng:\n{text}\n\nCảm xúc của đoạn tin: positive, negative hay neutral?"
        )
        yield EvalItem(
            id=iid,
            benchmark="vi-banking-sentiment",
            split=split,
            messages=messages(_SYSTEM_VI_SENTIMENT, user),
            target=Target("label", _VI_LABELS[label], options=_VI_LABELS),
            group=iid,
            lang="vi",
            meta={
                "question": text,
                "topic": str(row.get("chu_de") or ""),
                "paragraph": row.get("id_paragraph"),
            },
        )


# ---------------------------------------------------------------------- registry

SPECS: tuple[BenchmarkSpec, ...] = (
    *_CLASSIFICATION.values(),
    _NER,
    _FINRED,
    _ECTSUM,
    _VI_SENTIMENT,
)

ADAPTERS: dict[str, Callable[[Path, str], Iterable[EvalItem]]] = {
    **{f"finben-{task}": _label_adapter(task) for task in _CLASSIFICATION},
    "finben-ner": _ner,
    "finben-finred": _finred,
    "finben-ectsum": _ectsum,
    "vi-banking-sentiment": _vi_sentiment,
}
