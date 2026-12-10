"""Pieces the chat bot relies on: Binance quote and premium-index snapshots, provider rules,
the env file reader and the ``bot`` and ``live audit`` commands."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.adapters import _http
from vietquant.adapters.base import AdapterError
from vietquant.adapters.binance_usdm import BinanceUsdmData
from vietquant.adapters.rules import provider_rules
from vietquant.cli.bot import load_env_file
from vietquant.cli.main import main
from vietquant.markets.crypto import perpetual_for

D = Decimal
ROOT = Path(__file__).resolve().parents[1]


def test_book_ticker_and_premium_index_parse_the_documented_payloads(monkeypatch) -> None:
    seen: list[dict] = []
    payloads = {
        "/fapi/v1/ticker/bookTicker": {
            "symbol": "BTCUSDT",
            "bidPrice": "4.00000000",
            "bidQty": "431.00000000",
            "askPrice": "4.00000200",
            "askQty": "9.00000000",
            "time": 1589437530011,
        },
        "/fapi/v1/premiumIndex": {
            "symbol": "BTCUSDT",
            "markPrice": "11793.63104562",
            "indexPrice": "11781.80495970",
            "estimatedSettlePrice": "11781.16138815",
            "lastFundingRate": "0.00038246",
            "interestRate": "0.00010000",
            "nextFundingTime": 1597392000000,
            "time": 1597370495002,
        },
    }

    def fake(url: str, **kwargs):
        seen.append(dict(kwargs.get("params") or {}))
        return next(v for k, v in payloads.items() if k in url)

    monkeypatch.setattr(_http, "get_json", fake)
    data = BinanceUsdmData()
    quote = data.book_ticker("btcusdt")
    assert quote.instrument == "BINANCE_USDM:BTCUSDT"
    assert (quote.bid, quote.bid_size, quote.ask, quote.ask_size) == (
        D("4.00000000"),
        D("431.00000000"),
        D("4.00000200"),
        D("9.00000000"),
    )
    assert quote.ts_event == 1589437530011 * 1_000_000
    funding = data.premium_index("BTCUSDT")
    assert (funding.rate, funding.mark_price, funding.index_price) == (
        D("0.00038246"),
        D("11793.63104562"),
        D("11781.80495970"),
    )
    assert funding.next_funding_ns == 1597392000000 * 1_000_000
    assert seen == [{"symbol": "BTCUSDT"}] * 2
    monkeypatch.setattr(_http, "get_json", lambda url, **kw: {"symbol": "BTCUSDT"})
    with pytest.raises(AdapterError, match="unexpected payload"):
        data.book_ticker("BTCUSDT")


def test_provider_rules_builds_one_adapter_per_venue() -> None:
    asked: list[str] = []

    class Source:
        def rules(self, symbol: str):
            asked.append(symbol)
            return perpetual_for("0.1", "0.001", symbol=symbol)

    source = Source()
    out = provider_rules(
        ["HYPERLIQUID:BTC", "HYPERLIQUID:ETH", "HYPERLIQUID:BTC"],
        adapters={"HYPERLIQUID": source},
    )
    assert list(out) == ["HYPERLIQUID:BTC", "HYPERLIQUID:ETH"] and asked == ["BTC", "ETH"]
    with pytest.raises(ValueError, match="no rule source for venue 'NOWHERE'"):
        provider_rules(["NOWHERE:X"])


def test_env_file_sets_only_missing_names_and_never_echoes_a_bad_line(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("# c\nexport A='1 2'\nB=\"x\"\nC=keep\n\n")
    env = {"C": "already"}
    assert load_env_file(path, env) == ["A", "B"]
    assert env == {"A": "1 2", "B": "x", "C": "already"}
    path.write_text("123456:SECRET-looking-token\n")
    with pytest.raises(ValueError) as err:
        load_env_file(path, {})
    assert "SECRET" not in str(err.value) and ":1:" in str(err.value)


def test_bot_check_validates_the_example(capsys, monkeypatch) -> None:
    monkeypatch.delenv("VQ_TELEGRAM_TOKEN", raising=False)
    assert main(["bot", "check", str(ROOT / "examples/bot/telegram.json")]) == 0
    out = capsys.readouterr().out
    assert "session xv: paper, 4 instruments, ok" in out and "NOT SET" in out
    monkeypatch.setenv("VQ_TELEGRAM_TOKEN", "123:abc")
    main(["bot", "check", str(ROOT / "examples/bot/telegram.json")])
    assert "abc" not in capsys.readouterr().out


def test_bot_check_reports_a_bad_config(tmp_path: Path, capsys) -> None:
    bad = tmp_path / "bot.json"
    bad.write_text(json.dumps({"users": {"1": "king"}}))
    assert main(["bot", "check", str(bad)]) == 2
    assert "role must be one of" in capsys.readouterr().err


def test_read_token_prefers_the_variable_then_the_file(tmp_path: Path) -> None:
    from vietquant.cli.bot import read_token

    secret = tmp_path / "token"
    secret.write_text("123:abc\n")
    assert read_token("T", {"T": " 9:z "}) == "9:z"
    assert read_token("T", {"T_FILE": str(secret)}) == "123:abc"
    assert read_token("T", {}) is None
    with pytest.raises(ValueError, match="T_FILE"):
        read_token("T", {"T_FILE": str(tmp_path / "missing")})
