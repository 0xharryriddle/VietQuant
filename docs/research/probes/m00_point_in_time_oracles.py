"""Independent evaluation of the two dated examples in the M00 design note.

No VietQuant data/simulator implementation is imported or tested. Synthetic values only.
"""

from datetime import UTC, datetime


def instant(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    assert result.tzinfo is not None
    return result.astimezone(UTC)


def as_of(versions: list[tuple[str, int]], cut: str) -> int | None:
    eligible = [
        (instant(available), val)
        for available, val in versions
        if instant(available) <= instant(cut)
    ]
    return max(eligible)[1] if eligible else None


def recover(snapshot: int, ranges: list[tuple[int, int]]) -> tuple[str, int]:
    buffered = [(lo, hi) for lo, hi in ranges if hi > snapshot]
    assert buffered and buffered[0][0] <= snapshot <= buffered[0][1]
    local = snapshot
    for lo, hi in buffered:
        if hi < local:
            continue
        if lo > local + 1:
            return "gap", local
        local = hi
    return "ok", local


def main() -> None:
    v = [("2025-01-05T10:00:00Z", 100), ("2025-01-07T10:00:00Z", 103)]
    cases = [
        ("2025-01-06T10:00:00Z", 100),
        ("2025-01-07T10:00:00Z", 103),
        ("2025-01-08T10:00:00Z", 103),
    ]
    for cutoff, expected in cases:
        observed = as_of(v, cutoff)
        assert observed == expected, (cutoff, observed, expected)
    for cutoff, expected in cases:
        observed = as_of([*v, ("2025-01-09T10:00:00Z", 50)], cutoff)
        assert observed == expected, ("future mutation", cutoff, observed, expected)
    print("P1/P2:", len(cases), "as-of cases and", len(cases), "future-revision cases pass")

    ranges = [(99, 101), (102, 103), (105, 105)]
    status, version = recover(100, ranges)
    assert (status, version) == ("gap", 103), (status, version)
    print("P5: numeric range gap detected at 104; last valid", version)
    assert recover(100, [(99, 101), (102, 103), (104, 105)]) == ("ok", 105)
    print("P5 control: contiguous stream reaches 105")
    print("Scope: design-example arithmetic only; not a VietQuant runtime or exchange test.")


if __name__ == "__main__":
    main()
