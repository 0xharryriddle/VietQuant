"""WorfBench workflow-graph scoring (scorer ``graph_f1``), standard library only.

A response is a workflow in the WorfBench text format::

    Node:
    1: first subtask
    2: second subtask
    Edge: (START,1) (1,2) (2,END)

It is parsed into a graph (``START`` is node 0, ``END`` the last node) and compared with the
gold graph the way WorfEval does: predicted nodes are matched one-to-one to gold nodes by
maximum-weight bipartite matching over a similarity threshold, a predicted edge counts when both
ends are matched and the mapped edge is a gold edge, and the largest connected component of
those shared edges gives precision (over predicted nodes) and recall (over gold nodes).

Deviations from the official code (``zjunlp/WorfBench``, ``evaluator/graph_evaluator.py``):

* Node similarity is a lexical token F1 (Dice over word multisets), not the cosine of a
  sentence-transformer embedding, so no model is needed.  It is stricter on paraphrases, so
  scores are **not comparable** with published WorfEval numbers.  ``Target.meta["threshold"]``
  (default 0.5) is the match cut-off.
* The official code compares predicted edge indices with gold edge indices without mapping one
  to the other; here predicted edges are mapped through the node matching first.
* ``START`` only matches ``START`` and ``END`` only ``END``.

The score value is the graph F1.  ``detail`` also carries precision, recall and the sequence
(node) F1, the longest-increasing-subsequence F1 against the best of up to 20 topological orders.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from vietquant.evals.core import (
    EvalError,
    Score,
    Target,
    normalize_text,
    register_scorer,
    strip_reasoning,
)

__all__ = ["graph_scores", "node_scores", "parse_workflow", "workflow_graph"]

DEFAULT_THRESHOLD = 0.5
_NODE = re.compile(r"\d+[:.] (.+)")
_EDGE = re.compile(r"\(\s*(\d{1,9}|START)\s*,\s*(\d{1,9}|END)\s*\)")
_MAX_SORTS = 20
_MAX_SORT_NODES = 10


def parse_workflow(text: str) -> dict[str, Any] | None:
    """The graph of a workflow text: ``{"nodes": ["START", ..., "END"], "edges": [[u, v], ...]}``.

    ``None`` when the text has no ``Node`` section, no numbered node or no edge.  Edges that name
    a missing node are dropped, duplicates are kept once.
    """
    if "Node" not in text:
        return None
    nodes = [m.strip() for m in _NODE.findall(text)]
    if not nodes:
        return None
    nodes = ["START", *nodes, "END"]
    last = len(nodes) - 1
    edges: list[list[int]] = []
    seen: set[tuple[int, int]] = set()
    for left, right in _EDGE.findall(text):
        u = 0 if left == "START" else int(left)
        v = last if right == "END" else int(right)
        if u > last or v > last or (u, v) in seen:
            continue
        seen.add((u, v))
        edges.append([u, v])
    if not edges:
        return None
    return {"nodes": nodes, "edges": edges}


def workflow_graph(value: Any) -> dict[str, Any]:
    """A gold graph from a Target value: a graph dict or a workflow text."""
    graph = parse_workflow(value) if isinstance(value, str) else value
    if (
        not isinstance(graph, Mapping)
        or not isinstance(graph.get("nodes"), Sequence)
        or not isinstance(graph.get("edges"), Sequence)
    ):
        raise EvalError("graph_f1 target value must be a workflow text or {nodes, edges}")
    return {
        "nodes": [str(n) for n in graph["nodes"]],
        "edges": [[int(u), int(v)] for u, v in graph["edges"]],
    }


def _tokens(text: str) -> list[str]:
    tokens = normalize_text(text).split()
    return tokens or ([text.strip().lower()] if text.strip() else [])  # "a" is all article


def _similarity(left: list[str], right: list[str]) -> float:
    if not left or not right:
        return 0.0
    counts: dict[str, int] = {}
    for token in right:
        counts[token] = counts.get(token, 0) + 1
    common = 0
    for token in left:
        if counts.get(token, 0) > 0:
            counts[token] -= 1
            common += 1
    return 2 * common / (len(left) + len(right))


def _assign(weights: list[list[float]]) -> list[int]:
    """Maximum-weight assignment (Hungarian, O(n^3)) of rows to columns of a rectangular matrix
    of non-negative weights; ``-1`` for a row left without a column."""
    rows, cols = len(weights), len(weights[0]) if weights else 0
    size = max(rows, cols)
    if size == 0:
        return []
    cost = [
        [-(weights[i][j]) if i < rows and j < cols else 0.0 for j in range(size)]
        for i in range(size)
    ]
    inf = float("inf")
    u = [0.0] * (size + 1)
    v = [0.0] * (size + 1)
    owner = [0] * (size + 1)  # owner[j]: the 1-based row assigned to column j
    way = [0] * (size + 1)
    for i in range(1, size + 1):
        owner[0] = i
        j0 = 0
        minv = [inf] * (size + 1)
        used = [False] * (size + 1)
        while True:
            used[j0] = True
            i0, delta, j1 = owner[j0], inf, 0
            for j in range(1, size + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j], way[j] = cur, j0
                if minv[j] < delta:
                    delta, j1 = minv[j], j
            for j in range(size + 1):
                if used[j]:
                    u[owner[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
    result = [-1] * rows
    for j in range(1, size + 1):
        i = owner[j] - 1
        if 0 <= i < rows and j - 1 < cols:
            result[i] = j - 1
    return result


def _match(pred: Sequence[str], gold: Sequence[str], threshold: float) -> dict[int, int]:
    """Predicted index to gold index for matched nodes (START/END tied to themselves)."""
    mapping: dict[int, int] = {}
    ptok = [_tokens(n) for n in pred]
    gtok = [_tokens(n) for n in gold]
    free_p = list(range(len(pred)))
    free_g = list(range(len(gold)))
    for special in ("START", "END"):
        pi = [i for i in free_p if pred[i] == special]
        gi = [j for j in free_g if gold[j] == special]
        if pi and gi:
            mapping[pi[0]] = gi[0]
            free_p.remove(pi[0])
            free_g.remove(gi[0])
    free_p = [i for i in free_p if pred[i] not in ("START", "END")]
    free_g = [j for j in free_g if gold[j] not in ("START", "END")]
    weights = []
    for i in free_p:
        row = []
        for j in free_g:
            s = _similarity(ptok[i], gtok[j])
            row.append(s if s >= threshold and s > 0 else 0.0)
        weights.append(row)
    for a, b in enumerate(_assign(weights)):
        if b >= 0 and weights[a][b] > 0:
            mapping[free_p[a]] = free_g[b]
    return mapping


def _largest_component(nodes: set[int], edges: set[tuple[int, int]]) -> int:
    parent = {n: n for n in nodes}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        if u in parent and v in parent:
            parent[find(u)] = find(v)
    sizes: dict[int, int] = {}
    for n in nodes:
        root = find(n)
        sizes[root] = sizes.get(root, 0) + 1
    return max(sizes.values(), default=0)


def _f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def graph_scores(
    pred: Mapping[str, Any], gold: Mapping[str, Any], threshold: float = DEFAULT_THRESHOLD
) -> dict[str, float]:
    """``{"precision", "recall", "f1"}`` of the predicted graph against the gold graph."""
    pnodes, gnodes = list(pred["nodes"]), list(gold["nodes"])
    if not pnodes or not gnodes:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    mapping = _match(pnodes, gnodes, threshold)
    gold_edges = {(int(u), int(v)) for u, v in gold["edges"]}
    shared = set()
    for u, v in pred["edges"]:
        if u in mapping and v in mapping and (mapping[u], mapping[v]) in gold_edges:
            shared.add((mapping[u], mapping[v]))
    size = _largest_component(set(mapping.values()), shared)
    precision, recall = size / len(pnodes), size / len(gnodes)
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall)}


def _orders(graph: Mapping[str, Any]) -> list[list[str]]:
    """Up to 20 node orders of the gold graph (topological, ``START``/``END`` removed); the
    listed order when the graph is large or has a cycle."""
    nodes = list(graph["nodes"])
    plain = [n for n in nodes if n not in ("START", "END")]
    if len(nodes) >= _MAX_SORT_NODES:
        return [plain]
    succ: dict[int, list[int]] = {i: [] for i in range(len(nodes))}
    indeg = dict.fromkeys(range(len(nodes)), 0)
    for u, v in graph["edges"]:
        if 0 <= u < len(nodes) and 0 <= v < len(nodes):
            succ[u].append(v)
            indeg[v] += 1
    found: list[list[str]] = []

    def walk(order: list[int], degree: dict[int, int]) -> None:
        if len(found) >= _MAX_SORTS:
            return
        if len(order) == len(nodes):
            found.append([nodes[i] for i in order if nodes[i] not in ("START", "END")])
            return
        for i in range(len(nodes)):
            if degree[i] == 0 and i not in order:
                nxt = dict(degree)
                nxt[i] = -1
                for w in succ[i]:
                    nxt[w] -= 1
                walk([*order, i], nxt)

    walk([], dict(indeg))
    return found or [plain]


def node_scores(
    pred: Mapping[str, Any], gold: Mapping[str, Any], threshold: float = DEFAULT_THRESHOLD
) -> dict[str, float]:
    """WorfEval's sequence F1: matched nodes in increasing gold order, best of the gold orders."""
    plan = [n for n in pred["nodes"] if n not in ("START", "END")]
    best = {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not plan:
        return best
    for order in _orders(gold):
        if not order:
            continue
        mapping = _match(plan, order, threshold)
        run = [1] * len(plan)
        for i in range(len(plan)):
            for j in range(i):
                if i in mapping and j in mapping and mapping[i] > mapping[j]:
                    run[i] = max(run[i], run[j] + 1)
        correct = max(run) if mapping else 0
        precision, recall = correct / len(plan), correct / len(order)
        result = {"precision": precision, "recall": recall, "f1": _f1(precision, recall)}
        if result["f1"] > best["f1"]:
            best = result
    return best


@register_scorer("graph_f1")
def _score_graph_f1(target: Target, response: str) -> Score:
    """``value``: the gold workflow as a text or ``{"nodes": [...], "edges": [[u, v], ...]}``
    (``START`` first, ``END`` last).  ``meta["threshold"]``: node match cut-off.  The score is
    the graph F1 of the parsed response; an unparsable response scores 0."""
    gold = workflow_graph(target.value)
    threshold = float(target.meta.get("threshold", DEFAULT_THRESHOLD))
    pred = parse_workflow(strip_reasoning(response))
    if pred is None:
        return Score(0.0, None, detail="no workflow graph found in the response", unread=True)
    graph = graph_scores(pred, gold, threshold)
    seq = node_scores(pred, gold, threshold)
    return Score(
        graph["f1"],
        f"{len(pred['nodes']) - 2} nodes",
        detail=(
            f"graph P={graph['precision']:.3f} R={graph['recall']:.3f}; "
            f"node-sequence F1={seq['f1']:.3f}"
        ),
    )
