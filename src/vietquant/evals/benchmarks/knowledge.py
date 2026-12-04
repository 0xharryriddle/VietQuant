"""Knowledge benchmarks: multiple-choice exams in business, economics and finance, in English,
Chinese and Vietnamese, plus BizFinBench.v2 and one Vietnamese finance QA set.

========================  =========  ==========================================================
id                        language   what
========================  =========  ==========================================================
``mmlu-pro-business``     en         MMLU-Pro, category ``business`` (up to 10 options)
``mmlu-pro-economics``    en         MMLU-Pro, category ``economics``
``mmlu-business``         en         MMLU: accounting, econometrics, macro, micro, management,
                                     marketing, business ethics
``cflue``                 zh         Chinese financial exams (single, multiple, true/false)
``fineval``               zh         SUFE FinEval, 34 subjects (the ``val`` split: test labels
                                     are withheld by the authors)
``financeiq``             zh         Duxiaoman FinanceIQ, 10 professional qualification exams
``bizfinbench-v2``        en, zh     BizFinBench.v2 offline tasks, rule-graded (``bizfin``)
``vmlu``                  vi         VMLU economics, business, law and accounting subjects
                                     (the ``valid`` split: test labels are withheld)
``vi-vnfinsqa``           vi         Vietnamese stock-market QA written by securities analysts,
                                     judge graded
========================  =========  ==========================================================

Items carry one ``system`` message that states the answer format and a ``user`` message with the
question; multiple-choice items use the ``choice`` scorer with the correct letter(s) as value.
Multi-answer questions (CFLUE) ask for comma-separated letters.  The system prompts of Chinese and
Vietnamese sets are written in that language but keep the literal ``Final answer:`` marker.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from vietquant.evals import bizfin, judge  # noqa: F401  (register the "bizfin" and "judge" scorers)
from vietquant.evals.benchmarks import SYSTEM_CHOICE
from vietquant.evals.benchmarks._tabular import (
    LETTERS,
    UniqueIds,
    choice_block,
    field,
    messages,
    read_rows,
    require_file,
    rows_file,
)
from vietquant.evals.core import BenchmarkSpec, EvalError, EvalItem, Source, Target

__all__ = ["ADAPTERS", "SPECS"]

# ---------------------------------------------------------------------- prompts

_SYSTEM_MULTI_EN = (
    "You are a careful finance expert. Some questions have more than one correct option. Think it "
    "through, then end with one line that starts with 'Final answer:' followed by only the "
    "letters of all correct options separated by commas, for example 'Final answer: A, C'."
)
_SYSTEM_ZH = (
    "你是一位严谨的金融专家。请回答下面的选择题：单项选择题和判断题只选一个选项，多项选择题选出"
    "所有正确选项。先思考，最后一行以“Final answer:”开头，后面只写选项字母；多选题的字母之间用"
    "英文逗号分隔，例如“Final answer: A, C, D”。"
)
_SYSTEM_VI = (
    "Bạn là chuyên gia kinh tế, tài chính và kế toán. Hãy suy nghĩ rồi kết thúc câu trả lời bằng "
    "một dòng bắt đầu bằng 'Final answer:' theo sau là duy nhất chữ cái của phương án đúng."
)
_SYSTEM_VI_QA = (
    "Bạn là chuyên gia phân tích thị trường chứng khoán Việt Nam. Hãy trả lời bằng tiếng Việt, "
    "nêu số liệu cụ thể kèm đơn vị và kỳ báo cáo, và nói rõ khi bạn không chắc chắn. Kết thúc "
    "bằng một dòng 'Final answer:' theo sau là câu trả lời ngắn gọn."
)
_SYSTEM_BIZFIN = (
    "You are a financial expert. Follow the output format that the task asks for exactly, with no "
    "text outside it: the reply is graded by reading that format."
)


def _choice_item(
    uid: UniqueIds,
    *,
    benchmark: str,
    split: str,
    system: str,
    question: str,
    options: list[str],
    answer: str | list[str],
    lang: str,
    key: tuple[Any, ...],
    meta: dict[str, Any],
    header: str = "",
) -> EvalItem:
    iid = uid(*key, question, options)
    user = f"{header}{question}\n\n{choice_block(options)}"
    return EvalItem(
        id=iid,
        benchmark=benchmark,
        split=split,
        messages=messages(system, user),
        target=Target("choice", answer, options=tuple(options)),
        group=iid,
        lang=lang,
        meta={"question": question, **meta},
    )


def _check_split(benchmark: str, split: str, allowed: tuple[str, ...]) -> None:
    if split not in allowed:
        raise EvalError(f"{benchmark} has the splits {', '.join(allowed)}; got {split!r}")


def _letter(value: Any, count: int, where: str) -> str:
    letter = str(value).strip().upper()
    if len(letter) != 1 or LETTERS.find(letter) not in range(count):
        raise EvalError(f"{where}: answer {value!r} is not one of the {count} options")
    return letter


# ---------------------------------------------------------------------- MMLU-Pro and MMLU

_MMLU_PRO_REV = "b189ec765aa7ed75c8acfea42df31fdae71f97be"
_MMLU_REV = "c30699e8356da336a370243923dbaf21066bb9fe"
_MMLU_SUBJECTS = (
    "professional_accounting",
    "econometrics",
    "high_school_macroeconomics",
    "high_school_microeconomics",
    "management",
    "marketing",
    "business_ethics",
)


def _mmlu_pro_spec(category: str, title: str, domain: str) -> BenchmarkSpec:
    return BenchmarkSpec(
        id=f"mmlu-pro-{category}",
        title=f"MMLU-Pro, {title}",
        domain=domain,
        family="knowledge",
        tier="core",
        languages=("en",),
        license="MIT",
        paper="arXiv:2406.01574",
        year=2024,
        sources=(
            Source(
                "hf_rows",
                "TIGER-Lab/MMLU-Pro",
                _MMLU_PRO_REV,
                config=f"default|where=\"category\"='{category}'",
                split="test",
            ),
        ),
        eval_split="test",
        metric="accuracy",
        description=(
            f"The `{category}` category of MMLU-Pro: college-exam questions with up to ten "
            "options (A-J), reasoning heavy and harder than MMLU. Read through the "
            "datasets-server `/filter` endpoint, so only the category is downloaded."
        ),
        scorer="choice",
        homepage="https://github.com/TIGER-AI-Lab/MMLU-Pro",
        tags=("mcq", "economics" if category == "economics" else "business", "college"),
    )


def _mmlu_pro(category: str) -> Callable[[Path, str], Iterator[EvalItem]]:
    benchmark = f"mmlu-pro-{category}"

    def adapter(raw_dir: Path, split: str) -> Iterator[EvalItem]:
        _check_split(benchmark, split, ("test",))
        uid = UniqueIds(benchmark)
        for row in read_rows(rows_file(raw_dir, "default", "test")):
            if row.get("category") != category:
                continue
            options = [str(o) for o in field(row, "options")]
            number = row.get("question_id")
            yield _choice_item(
                uid,
                benchmark=benchmark,
                split=split,
                system=SYSTEM_CHOICE,
                question=str(field(row, "question")).strip(),
                options=options,
                answer=_letter(field(row, "answer"), len(options), f"{benchmark} {number}"),
                lang="en",
                key=(number,),
                meta={"question_id": number, "src": str(row.get("src", ""))},
                header=f"The following is a multiple choice question about {category}.\n\n",
            )

    return adapter


_MMLU = BenchmarkSpec(
    id="mmlu-business",
    title="MMLU, business and economics subjects",
    domain="business",
    family="knowledge",
    tier="core",
    languages=("en",),
    license="MIT",
    paper="arXiv:2009.03300",
    year=2021,
    sources=tuple(
        Source("hf_rows", "cais/mmlu", _MMLU_REV, config=subject, split="test")
        for subject in _MMLU_SUBJECTS
    ),
    eval_split="test",
    metric="accuracy",
    description=(
        "Seven MMLU subjects (professional accounting, econometrics, high-school macroeconomics "
        "and microeconomics, management, marketing, business ethics), four options each, 1,461 "
        "test questions in all. MMLU is old and close to saturated; it anchors comparisons with "
        "earlier work."
    ),
    scorer="choice",
    homepage="https://github.com/hendrycks/test",
    tags=("mcq", "business", "classic"),
)


def _mmlu(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("mmlu-business", split, ("test",))
    uid = UniqueIds("mmlu-business")
    for subject in _MMLU_SUBJECTS:
        name = subject.replace("_", " ")
        for row in read_rows(rows_file(raw_dir, subject, "test")):
            options = [str(c) for c in field(row, "choices")]
            index = field(row, "answer")
            if not isinstance(index, int) or not 0 <= index < len(options):
                raise EvalError(f"mmlu-business {subject}: answer {index!r} is not an option index")
            yield _choice_item(
                uid,
                benchmark="mmlu-business",
                split=split,
                system=SYSTEM_CHOICE,
                question=str(field(row, "question")).strip(),
                options=options,
                answer=LETTERS[index],
                lang="en",
                key=(subject,),
                meta={"subject": subject},
                header=f"The following is a multiple choice question about {name}.\n\n",
            )


# ---------------------------------------------------------------------- CFLUE

_CFLUE_REV = "adcf2643b83dfaed79d43ed916716ac57e88544a"
_CFLUE_FILES = {"train": "train.json", "val": "val.json", "test": "test.json"}

_CFLUE = BenchmarkSpec(
    id="cflue",
    title="CFLUE (Chinese financial qualification exams)",
    domain="finance",
    family="knowledge",
    tier="extended",
    languages=("zh",),
    license="CC-BY-NC-SA-4.0 (dataset, per the aliyun/cflue README; the HF card has no licence)",
    paper="arXiv:2405.10542",
    year=2024,
    sources=(
        Source(
            "hf",
            "DianJin/CFLUE",
            _CFLUE_REV,
            tuple(_CFLUE_FILES.values()),
        ),
    ),
    eval_split="test",
    metric="accuracy (exact set of letters for multiple-answer questions)",
    description=(
        "Questions from Chinese banking, securities, fund, futures, insurance, accounting and "
        "economist exams: single choice (2,345 test), multiple choice (1,172) and true/false "
        "(347). The test split of the HF release carries its answers. The `choices` column is "
        "the text of a Python dict and is parsed safely with `ast.literal_eval`. Non-commercial "
        "licence."
    ),
    train_splits=("train",),
    commercial=False,
    scorer="choice",
    homepage="https://github.com/aliyun/cflue",
    tags=("mcq", "chinese", "exam", "multi-answer"),
)


def _cflue_choices(raw: Any, where: str) -> dict[str, str]:
    try:
        parsed = ast.literal_eval(raw) if isinstance(raw, str) else raw
    except (ValueError, SyntaxError):
        raise EvalError(f"{where}: choices is not a Python literal") from None
    if not isinstance(parsed, dict) or not parsed:
        raise EvalError(f"{where}: choices must be a dict of letter to text")
    return {str(k).strip().upper(): str(v) for k, v in parsed.items()}


def _cflue(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("cflue", split, tuple(_CFLUE_FILES))
    uid = UniqueIds("cflue")
    for number, row in enumerate(read_rows(require_file(raw_dir, _CFLUE_FILES[split]))):
        where = f"cflue {split} row {number}"
        mapping = _cflue_choices(field(row, "choices"), where)
        letters = sorted(mapping)
        options = [mapping[k] for k in letters]
        rename = {old: LETTERS[i] for i, old in enumerate(letters)}
        raw_answer = str(field(row, "answer")).strip().upper()
        answers = [rename[ch] for ch in re.findall(r"[A-Z]", raw_answer) if ch in rename]
        kind = str(row.get("task", "")).strip()
        if not answers or len(answers) != len(set(re.findall(r"[A-Z]", raw_answer))):
            raise EvalError(f"{where}: answer {raw_answer!r} does not match the options")
        multi = len(answers) > 1 or kind == "多项选择题"
        yield _choice_item(
            uid,
            benchmark="cflue",
            split=split,
            system=_SYSTEM_ZH,
            question=str(field(row, "question")).strip(),
            options=options,
            answer=sorted(answers) if multi else answers[0],
            lang="zh",
            key=(split, str(row.get("科目", "")), str(row.get("章节", ""))),
            meta={
                "exam": str(row.get("名称", "")),
                "subject": str(row.get("科目", "")),
                "chapter": str(row.get("章节", "")),
                "task": kind,
            },
            header=f"【{kind}】" if kind else "",
        )


# ---------------------------------------------------------------------- FinEval

_FINEVAL_REV = "ab300028f8836f14c28e80d4e96984bca9902a85"

_FINEVAL = BenchmarkSpec(
    id="fineval",
    title="FinEval (SUFE, academic knowledge, validation split)",
    domain="finance",
    family="knowledge",
    tier="extended",
    languages=("zh",),
    license="CC-BY-NC-SA-4.0",
    paper="arXiv:2308.09975",
    year=2023,
    sources=(Source("hf", "SUFE-AIFLM-Lab/FinEval", _FINEVAL_REV, ("FinEval.zip",)),),
    eval_split="val",
    metric="accuracy",
    description=(
        "Four-option questions in 34 finance, economics, accounting and certification subjects. "
        "The authors withhold the labels of the 3,340 `test` questions (results are submitted to "
        "them), so this benchmark scores the 1,151 `val` questions, which carry answers; the "
        "`dev` split (170 questions, with explanations) is the few-shot set. Scores are not "
        "comparable to the published FinEval test accuracy. The zip is extracted by `fetch`."
    ),
    commercial=False,
    scorer="choice",
    homepage="https://github.com/SUFE-AIFLM-Lab/FinEval",
    tags=("mcq", "chinese", "exam"),
)


def _fineval(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("fineval", split, ("val", "dev"))
    directory = Path(raw_dir) / split
    files = sorted(directory.glob("*.csv")) if directory.is_dir() else []
    if not files:
        raise EvalError(f"fineval: no {split}/*.csv under {raw_dir}; fetch the benchmark first")
    uid = UniqueIds("fineval")
    for path in files:
        subject = path.stem.removesuffix(f"_{split}")
        for row in read_rows(path):
            options = [str(field(row, letter)) for letter in "ABCD"]
            yield _choice_item(
                uid,
                benchmark="fineval",
                split=split,
                system=_SYSTEM_ZH,
                question=str(field(row, "question")).strip(),
                options=options,
                answer=_letter(field(row, "answer"), 4, f"fineval {subject} {row.get('id')}"),
                lang="zh",
                key=(subject, row.get("id")),
                meta={"subject": subject, "row": str(row.get("id", ""))},
            )


# ---------------------------------------------------------------------- FinanceIQ

_FINANCEIQ_REV = "fca1d9ceb6925041264d211b9ddf7264e8145248"
_FINANCEIQ_SUBJECTS = (
    "保险从业资格CICE",
    "基金从业资格",
    "期货从业资格",
    "注册会计师（CPA）",
    "理财规划师",
    "税务师",
    "精算师-金融数学",
    "经济师",
    "证券从业资格",
    "银行从业资格",
)

_FINANCEIQ = BenchmarkSpec(
    id="financeiq",
    title="FinanceIQ (Duxiaoman, Chinese professional finance exams)",
    domain="finance",
    family="knowledge",
    tier="extended",
    languages=("zh",),
    license="CC-BY-NC-SA-4.0",
    paper="",
    year=2023,
    sources=(
        Source(
            "hf",
            "Duxiaoman-DI/FinanceIQ",
            _FINANCEIQ_REV,
            tuple(f"data/{s}/{name}.csv" for s in ("test", "dev") for name in _FINANCEIQ_SUBJECTS),
        ),
    ),
    eval_split="test",
    metric="accuracy",
    description=(
        "Four-option questions from ten Chinese professional exams (CPA, fund, securities, "
        "futures, banking, insurance, tax, economist, financial planner, actuarial maths). "
        "One CSV per subject and split; `dev` holds the few-shot examples. The dataset card "
        "is empty: no paper, and the licence is the one in its metadata."
    ),
    commercial=False,
    scorer="choice",
    homepage="https://huggingface.co/datasets/Duxiaoman-DI/FinanceIQ",
    tags=("mcq", "chinese", "exam"),
)


def _financeiq(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("financeiq", split, ("test", "dev"))
    uid = UniqueIds("financeiq")
    for subject in _FINANCEIQ_SUBJECTS:
        for number, row in enumerate(
            read_rows(require_file(raw_dir, f"data/{split}/{subject}.csv"))
        ):
            options = [str(field(row, letter)) for letter in "ABCD"]
            yield _choice_item(
                uid,
                benchmark="financeiq",
                split=split,
                system=_SYSTEM_ZH,
                question=str(field(row, "Question")).strip(),
                options=options,
                answer=_letter(field(row, "Answer"), 4, f"financeiq {subject} row {number}"),
                lang="zh",
                key=(subject, number),
                meta={"subject": subject},
            )


# ---------------------------------------------------------------------- BizFinBench.v2

_BIZFIN_REV = "16983117cd5022097d672f06cb951b9e981754e4"
# task file stem (without the _en / _cn suffix) -> (grader kind, extra target meta)
_BIZFIN_TASKS: dict[str, tuple[str, dict[str, Any]]] = {
    "anomaly_information_tracing": ("ids_partial", {}),
    "conterfactual": ("number", {}),
    "event_logic_reasoning": ("order", {}),
    "financial_data_description": ("ids_exact", {}),
    "financial_multi-turn_perception": ("dialog_map", {}),
    "financial_quantitative_computation": ("number", {}),
    "financial_report_analysis": ("letters", {}),
    "stock_price_predict": ("interval", {"width": 0.01}),
    "user_sentiment_analysis": ("interval", {"width": 0.10}),
}
_BIZFIN_FILES = {
    "en": [f"en/{task}_en.jsonl" for task in _BIZFIN_TASKS if task != "financial_report_analysis"],
    "cn": [
        f"cn/{task}.jsonl" if task == "financial_report_analysis" else f"cn/{task}_cn.jsonl"
        for task in _BIZFIN_TASKS
    ],
}

_BIZFIN = BenchmarkSpec(
    id="bizfinbench-v2",
    title="BizFinBench.v2 (offline tasks, rule-graded)",
    domain="finance",
    family="knowledge",
    tier="extended",
    languages=("en", "zh"),
    # The HF card says apache-2.0; the repository README says data CC BY-NC 4.0, research use
    # only, and that is the stricter terms, recorded here.
    license="CC-BY-NC-4.0 (data, per the GitHub README; the HF card says apache-2.0)",
    paper="arXiv:2601.06401",
    year=2026,
    sources=(
        Source(
            "hf",
            "HiThink-Research/BizFinBench.v2",
            _BIZFIN_REV,
            tuple(_BIZFIN_FILES["en"] + _BIZFIN_FILES["cn"]),
        ),
    ),
    eval_split="test",
    metric="task accuracy (rule-based graders of the benchmark, macro-averaged by the report)",
    description=(
        "Questions from real Chinese and US equity-platform queries: anomaly tracing, event "
        "ordering, data checking, multi-turn perception, quantitative and counterfactual "
        "computation, report comparison (zh only), stock-price and sentiment-score intervals. "
        "Only the offline tasks are included (the online portfolio task needs a live market). "
        "The prompts are long (up to ~25k tokens) and the download is ~520 MB. Splits: `test` "
        "(both languages), `en`, `cn`. Graded by the `bizfin` scorer, which re-implements the "
        "benchmark's per-task graders. The licence terms disagree (HF card apache-2.0, "
        "repository README CC BY-NC 4.0 research use only); the stricter one is recorded."
    ),
    commercial=False,
    scorer="bizfin",
    homepage="https://github.com/HiThink-Research/BizFinBench.v2",
    tags=("rule-based", "long-context", "bilingual"),
)


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return ""


def _ids(text: str) -> list[int]:
    return [int(n) for n in re.findall(r"-?\d+", text)]


def _bizfin_target(task: str, row: dict[str, Any], where: str) -> Target:
    kind, extra = _BIZFIN_TASKS[task]
    try:
        raw = row["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise EvalError(f"{where}: no gold answer in choices[0].message.content") from None
    gold: Any = raw[0].get("text") if isinstance(raw, list) and raw else raw
    meta: dict[str, Any] = {"kind": kind, "task": task, **extra}
    if kind in {"ids_partial", "order"}:
        return Target("bizfin", _ids(str(gold)), meta=meta)
    if kind == "ids_exact":
        parsed = json.loads(gold) if isinstance(gold, str) else gold
        return Target("bizfin", [int(i) for i in parsed], meta=meta)
    if kind == "dialog_map":
        parsed = json.loads(gold) if isinstance(gold, str) else gold
        pairs = [
            {
                "id": int(item.get("description_id", item.get("描述编号"))),
                "answer": [int(i) for i in item["answer"]],
            }
            for item in parsed
        ]
        return Target("bizfin", pairs, meta=meta)
    if kind == "number":
        return Target("bizfin", gold, rel=0.0, abs_tol=1e-4, meta=meta)
    if kind == "interval":
        match = re.search(r"[-+]?\d+(?:\.\d+)?", str(gold).replace(",", ""))
        if match is None:
            raise EvalError(f"{where}: gold value {gold!r} is not a number")
        return Target("bizfin", float(match.group()), meta=meta)
    return Target("bizfin", str(gold).strip(), meta=meta)


def _bizfin(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("bizfinbench-v2", split, ("test", "en", "cn"))
    uid = UniqueIds("bizfinbench-v2")
    for lang in ("en", "cn"):
        if split in {"en", "cn"} and split != lang:
            continue
        for relative in _BIZFIN_FILES[lang]:
            task = Path(relative).stem.removesuffix("_en").removesuffix("_cn")
            for number, row in enumerate(read_rows(require_file(raw_dir, relative))):
                where = f"bizfinbench-v2 {relative} row {number}"
                try:
                    prompt = "".join(_text_of(m.get("content")) for m in row["messages"]).strip()
                except (KeyError, TypeError, AttributeError):
                    raise EvalError(f"{where}: no messages") from None
                target = _bizfin_target(task, row, where)
                if task == "financial_multi-turn_perception" and not target.value:
                    continue  # no gold description: the official grader divides by zero
                iid = uid(lang, task, prompt)
                yield EvalItem(
                    id=iid,
                    benchmark="bizfinbench-v2",
                    split=split,
                    messages=messages(_SYSTEM_BIZFIN, prompt),
                    target=target,
                    group=iid,
                    lang="en" if lang == "en" else "zh",
                    meta={"task": task, "config": lang, "question": prompt},
                )


# ---------------------------------------------------------------------- VMLU

_VMLU_REV = "c13b946c3b8a1c41368346bcbd9a811ccebac8cc"
# VMLU subject ids (README of ZaloAI-Jaist/VMLU) that are economics, business, law or accounting
_VMLU_SUBJECTS = {
    "26": "business_administration",
    "28": "macroeconomics",
    "29": "microeconomics",
    "38": "business_law",
    "41": "economic_law",
    "50": "accountant",
    "55": "tax_accountant",
}
_VMLU_PREFIX = re.compile(r"^\s*[A-Z][.)]\s*")

_VMLU = BenchmarkSpec(
    id="vmlu",
    title="VMLU, economics, business, law and accounting subjects",
    domain="business",
    family="knowledge",
    tier="core",
    languages=("vi",),
    license="unspecified (VMLU README: licence TBU; the mirror's card has none)",
    paper="arXiv:2404.01196",
    year=2024,
    sources=(
        Source(
            "hf",
            "ura-hcmut/vmlu_vi",
            _VMLU_REV,
            ("valid.jsonl", "dev.jsonl"),
        ),
    ),
    eval_split="valid",
    metric="accuracy",
    description=(
        "Vietnamese four-option exam questions from seven VMLU subjects: business "
        "administration, macroeconomics, microeconomics, business law, economic law, accountant "
        "and tax accountant. The official test labels are withheld (answers go to vmlu.ai), so "
        "this scores the `valid` split of those subjects (92 questions); `dev` (the few-shot "
        "set, 38) is also available. The set is small: read differences of a few points as "
        "noise. Data comes from the ura-hcmut mirror of the official files, whose id prefix is "
        "the subject number of the VMLU README. Licence unspecified, so treated as non-commercial."
    ),
    commercial=False,
    scorer="choice",
    homepage="https://vmlu.ai",
    tags=("mcq", "vietnamese", "exam", "vn"),
)


def _vmlu(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("vmlu", split, ("valid", "dev"))
    uid = UniqueIds("vmlu")
    for row in read_rows(require_file(raw_dir, f"{split}.jsonl")):
        code = str(field(row, "id")).split("-", 1)[0]
        if code not in _VMLU_SUBJECTS:
            continue
        options = [_VMLU_PREFIX.sub("", str(c)) for c in field(row, "choices")]
        yield _choice_item(
            uid,
            benchmark="vmlu",
            split=split,
            system=_SYSTEM_VI,
            question=str(field(row, "question")).strip(),
            options=options,
            answer=_letter(field(row, "answer"), len(options), f"vmlu {row['id']}"),
            lang="vi",
            key=(row["id"],),
            meta={"vmlu_id": str(row["id"]), "subject": _VMLU_SUBJECTS[code]},
        )


# ---------------------------------------------------------------------- VNFinsQA

_VNFINSQA_REV = "3345135c339de5a41df21de65064236420d771e0"

_VNFINSQA = BenchmarkSpec(
    id="vi-vnfinsqa",
    title="VNFinsQA (Vietnamese stock-market QA, closed-book)",
    domain="finance",
    family="knowledge",
    tier="extended",
    languages=("vi",),
    license="CC-BY-NC-4.0",
    paper="",
    year=2026,
    sources=(Source("hf", "duykhangh/VNFinsQA", _VNFINSQA_REV, ("test.jsonl",)),),
    eval_split="test",
    metric="judge accuracy against the analyst's reference answer",
    description=(
        "790 Vietnamese questions on the HOSE/HNX stock market from a securities firm's "
        "production logs, answered by certified analysts (factual lookups, stock analysis, "
        "valuation, screening, macro). The benchmark was built for retrieval-augmented systems: "
        "many answers need market data from 2020-2024 that a model cannot know, so closed-book "
        "scores are low and mostly measure what the model remembers; compare models, not "
        "systems. Graded by an LLM judge against `ground_truth`. The paper is under review "
        "(CIKM 2026), so no arXiv id."
    ),
    judge=True,
    commercial=False,
    scorer="judge",
    homepage="https://huggingface.co/datasets/duykhangh/VNFinsQA",
    tags=("closed-book", "judge", "vietnamese", "vn", "stock-market"),
)

_JUDGE_RUBRIC_VI = (
    "The reference was written by a securities analyst. Mark the response correct when it "
    "states the same key facts and figures as the reference (rounding and wording may differ) "
    "and does not contradict it; extra correct detail is fine, missing key figures are not."
)


def _vnfinsqa(raw_dir: Path, split: str) -> Iterator[EvalItem]:
    _check_split("vi-vnfinsqa", split, ("test",))
    uid = UniqueIds("vi-vnfinsqa")
    for row in read_rows(require_file(raw_dir, "test.jsonl")):
        question = str(field(row, "question")).strip()
        reference = str(field(row, "ground_truth")).strip()
        iid = uid(row.get("vnfinsqa_id"), question)
        yield EvalItem(
            id=iid,
            benchmark="vi-vnfinsqa",
            split=split,
            messages=messages(_SYSTEM_VI_QA, question),
            target=Target(
                "judge",
                reference,
                meta={
                    "judge_kind": "generic",
                    "reference": reference,
                    "reference_short": str(row.get("ground_truth_short") or ""),
                    "rubric": _JUDGE_RUBRIC_VI,
                },
            ),
            group=iid,
            lang="vi",
            meta={
                "question": question,
                "vnfinsqa_id": str(row.get("vnfinsqa_id", "")),
                "category": str(row.get("question_category", "")),
                "difficulty": str(row.get("difficulty", "")),
                "tickers": str(row.get("tickers") or ""),
                "requires_multi_doc": bool(row.get("requires_multi_doc")),
                "mode": "closed-book",
            },
        )


# ---------------------------------------------------------------------- registry

SPECS: tuple[BenchmarkSpec, ...] = (
    _mmlu_pro_spec("business", "business", "business"),
    _mmlu_pro_spec("economics", "economics", "business"),
    _MMLU,
    _CFLUE,
    _FINEVAL,
    _FINANCEIQ,
    _BIZFIN,
    _VMLU,
    _VNFINSQA,
)

ADAPTERS: dict[str, Callable[[Path, str], Iterable[EvalItem]]] = {
    "mmlu-pro-business": _mmlu_pro("business"),
    "mmlu-pro-economics": _mmlu_pro("economics"),
    "mmlu-business": _mmlu,
    "cflue": _cflue,
    "fineval": _fineval,
    "financeiq": _financeiq,
    "bizfinbench-v2": _bizfin,
    "vmlu": _vmlu,
    "vi-vnfinsqa": _vnfinsqa,
}
