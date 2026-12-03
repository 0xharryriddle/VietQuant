"""Brief parsing: accepted example, rejected shapes, schema mirrors the parser."""

from __future__ import annotations

import copy
import json

import pytest

from vietquant.video.brief import BRIEF_SCHEMA, example_brief, is_synthetic, parse_brief
from vietquant.video.storyboard import VideoError


def _example() -> dict:
    return copy.deepcopy(example_brief("en"))


def test_example_parses_and_is_synthetic_and_deterministic() -> None:
    for lang in ("vi", "en"):
        a, b = example_brief(lang), example_brief(lang)
        assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        brief = parse_brief(a)
        assert brief.lang == lang
        assert len(brief.series) == 3 and len(brief.news) == 4
        assert brief.subject().id == "vnindex" and brief.benchmark().id == "vn30"
        assert is_synthetic(brief.sources)
        assert "synthetic" in json.dumps(a).casefold() or "mô phỏng" in a["title"]
        assert brief.as_of.isoformat() == "2026-12-03"


def test_roundtrip_through_to_dict_keeps_hash() -> None:
    brief = parse_brief(example_brief("vi"))
    again = parse_brief(json.loads(json.dumps(brief.to_dict())))
    assert again.sha256() == brief.sha256()
    assert again == brief


def test_defaults_are_documented() -> None:
    d = _example()
    for key in ("format", "platform", "theme", "as_of", "template"):
        d.pop(key)
    brief = parse_brief(d)
    assert (brief.platform, brief.theme, brief.template) == ("generic", "dark", "market_wrap")
    assert brief.format == "portrait"  # the template's preferred canvas
    assert brief.as_of == brief.series[0].points[-1][0]


def test_schema_mirrors_parser_fields() -> None:
    props = BRIEF_SCHEMA["properties"]
    assert set(props) == {
        "title", "lang", "format", "platform", "theme", "as_of", "template", "series",
        "news", "sources", "notes", "audience", "target_seconds",
    }  # fmt: skip
    assert BRIEF_SCHEMA["additionalProperties"] is False
    assert BRIEF_SCHEMA["$schema"].endswith("2020-12/schema")
    series = props["series"]["items"]
    assert set(series["properties"]) == {"id", "name", "unit", "points", "source", "role"}
    assert set(props["news"]["items"]["properties"]) >= {"id", "headline", "source", "published"}
    assert all("description" in p for p in props.values())
    # the example validates against the declared required fields
    assert set(BRIEF_SCHEMA["required"]) <= set(example_brief())


def _set(path: list, value, d=None) -> dict:
    d = d or _example()
    target = d
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return d


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda d: d.update(colour="red"), "colour"),
        (lambda d: _set(["series", 0, "extra"], 1, d), "extra"),
        (lambda d: _set(["series", 0, "points", 3], ["2026-09-04", float("nan")], d), "NaN"),
        (lambda d: _set(["series", 0, "points", 3], ["2026-09-04", float("inf")], d), "infinity"),
        (lambda d: _set(["series", 0, "points", 3], ["2026-09-01", 5.0], d), "not in ascending"),
        (lambda d: _set(["series", 0, "points", 3, 0], "04/09/2026", d), "ISO date"),
        (lambda d: _set(["series", 0, "points"], [["2026-09-01", 1.0]], d), "2 to"),
        (lambda d: _set(["series", 0, "source"], "nope", d), "not an id in sources"),
        (lambda d: _set(["news", 0, "source"], "nope", d), "not an id in sources"),
        (lambda d: _set(["news", 0, "series"], ["ghost"], d), "not a series id"),
        (lambda d: _set(["news", 0, "published"], "yesterday", d), "published"),
        (lambda d: _set(["news", 0, "published"], "2027-01-01", d), "after as_of"),
        (lambda d: d.update(platform="shorts", format="landscape"), "takes portrait"),
        (lambda d: d.update(lang="fr"), "lang"),
        (lambda d: d["series"][1].update(role="subject"), "at most one"),
        (lambda d: d["series"][0].update(role="peer"), "role 'subject'"),
        (lambda d: d["series"].append(copy.deepcopy(d["series"][0])), "duplicate series"),
        (lambda d: d.update(as_of="2026-11-01"), "after as_of"),
        (lambda d: d.update(target_seconds=5), "target_seconds"),
        (lambda d: d.update(target_seconds=999, platform="shorts"), "accepts at most"),
        (lambda d: d.pop("title"), "title"),
        (lambda d: d.update(sources=[]), "sources"),
    ],
)
def test_rejections_name_the_field(mutate, needle: str) -> None:
    d = _example()
    mutate(d)
    with pytest.raises(VideoError) as err:
        parse_brief(d)
    assert needle in str(err.value)


def test_limits_on_series_points_and_news() -> None:
    d = _example()
    d["series"] = [dict(d["series"][0], id=f"s{i}", role="subject" if i == 0 else "peer")
                   for i in range(21)]  # fmt: skip
    with pytest.raises(VideoError, match="1 to 20"):
        parse_brief(d)
    d = _example()
    d["series"][0]["points"] = [
        [f"{2000 + i // 365}-{(i % 365) // 31 + 1:02d}-{i % 28 + 1:02d}", 1.0] for i in range(5001)
    ]
    with pytest.raises(VideoError):
        parse_brief(d)
    d = _example()
    d["news"] = [dict(d["news"][0], id=f"n{i}") for i in range(41)]
    with pytest.raises(VideoError, match="at most 40"):
        parse_brief(d)
