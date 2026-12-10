"""Security audit (network): webhook intake refuses malformed timestamps with a stable error."""

from __future__ import annotations

import json

import pytest

from vietquant.runtime.webhook import WebhookError, WebhookIntake


@pytest.mark.parametrize("stamp", ["0001-01-01T00:00:00+14:00", "9999-12-31T23:59:59-14:00"])
def test_iso_timestamp_outside_the_utc_range_is_refused_not_a_crash(stamp: str) -> None:
    secret = "s" * 20
    intake = WebhookIntake(secret, mode="secret")
    body = json.dumps({"symbol": "AAA", "side": "buy", "qty": 1, "ts": stamp, "secret": secret})
    with pytest.raises(WebhookError) as caught:
        intake.check(body)
    assert caught.value.code == "bad_timestamp"
