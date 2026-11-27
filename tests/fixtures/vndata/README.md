# VN reference and flow fixtures

Synthetic payloads: every number, symbol and date was made up for these tests. Nothing was
recorded from a live service. The shapes (field names, nesting, string-typed numbers, date
formats) follow the official documentation read on 2026-11-27.

## `ssi.json` - SSI FastConnect Data v3 (developers.ssi.com.vn/docs/api-reference)

| Key | Documentation page | Notes |
|---|---|---|
| `securitiesByBoard_*` | `data-securitiesByBoard` | Array of `symbol`, `symbolNameVi/En`, `board`, `lotSize`, `maturityDate`, `firstTradingDate`, `lastTradingDate`, `cwUnderlyingSymbol`, `cwExercisePrice`, `cwExecutionRatio`, `listedShare`, `icbCode`, `icbName`, `iIndex`, `iNav`, `openInterest`, `settlementPrice`. The `index` variant keeps only `symbol` and `board`. |
| `corporateActions` (keyed by `from`) | `data-corporateActions` | Paged object (`pageSize`, `pageIndex`, `pagesCount`, `itemsCount`, `data`). The `ABC` row has empty `exrightDate`/`ratio`, which the page documents for announced events. `from`/`to` span at most 5 days. |
| `masterdata_20261012` | `data-masterData` | Paged object; rows have `symbol`, `exchange`, `tradingDate`, `ceiling`, `floor`, `refPrice`. The `DER` row is a derivative (points). |
| `securitiesSummary_HPG`, `securitiesSummary_VNINDEX` | `data-securitiesSummary` | Paged object; `totalForeignBuy(Value)`, `totalForeignSell(Value)`, `remainForeignRoom`, `totalForeignRoom`, `totalDeal(Value)`. Rows are deliberately out of date order. |
| `indexSummary_VN30` (keyed by `tradingDate`) | `data-indexSummary` | Array; `totalProp*`, `totalBuyForeign*`, `totalSellForeign*`, `netPurchasesForeign*`. |

[unverified] against the real service: the numeric strings' units (the pages show `"string"`
only), the `YYYY/MM/DD` format of `tradingDate` in the summary endpoints (the corporate-action
page uses it), and the `iNav`/`cwUnderlyingSymbol` based kind inference of
`SsiVnData.listing`.

## `dnse.json` - DNSE OpenAPI (`dnse-tech/openapi-sdk`, `spec/dnse-openapi-2026-09-15.yaml`)

| Key | Spec path | Notes |
|---|---|---|
| `instruments_*` | `GET /market/instruments` | `{data, total, page, pageSize}`; `indexName` is a list. |
| `secdef_*` | `GET /price/{symbol}/secdef` | Array per board; prices in thousands of VND, `time` in GMT+7. |
| `foreign_trading_ACB_20260803` | `GET /price/{symbol}/foreign-trading` | `{foreigners, nextPageToken}`. The first row repeats the spec's sample: `foreignerBuyPossibleQuantity` above `foreignerOrderLimitQuantity`. |
| `trades_*` | `GET /price/{symbol}/trades` | `{trades, nextPageToken}`; `boardId` G1 round lot, T1/T3/T4/T6 put-through; `side` BUY/SELL/UNSPECIFIED. |
| `working_dates` | `GET /market/working-dates` | `{workingDates: [YYYY-MM-DD]}`. |

[unverified]: that `trades` takes the page token back as `nextPageToken` (the spec lists the
response field but no request parameter), the units of the foreign `*TradedAmount` fields, and
whether `working-dates` accepts a range.
