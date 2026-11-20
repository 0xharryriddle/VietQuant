"""Local data lake: Hive-partitioned Parquet, DuckDB queries, incremental ingestion.

Needs the ``vietquant[data]`` extra (pyarrow, duckdb) when a lake is actually used;
importing this package does not.  See :mod:`vietquant.lake.store` for the storage model.
"""

from __future__ import annotations

from vietquant.lake.catalog import DATASETS, CoverageLog, Dataset, Partition
from vietquant.lake.ingest import IngestReport, SymbolReport, ingest_bars
from vietquant.lake.sink import ParquetEventSink
from vietquant.lake.store import CompactSummary, Lake, LakeError, WriteSummary, default_root

__all__ = [
    "DATASETS",
    "CompactSummary",
    "CoverageLog",
    "Dataset",
    "IngestReport",
    "Lake",
    "LakeError",
    "ParquetEventSink",
    "Partition",
    "SymbolReport",
    "WriteSummary",
    "default_root",
    "ingest_bars",
]
