"""Security audit (untrusted files): no XML parser sees a DOCTYPE, whatever the encoding."""

from __future__ import annotations

import io
import zipfile

import pytest

from vietquant.adapters.base import AdapterError
from vietquant.macro import sdmx
from vietquant.macro.providers import _common as common
from vietquant.macro.providers import vcb

ENTITY_DOC = "<!DOCTYPE r [<!ENTITY e 'boom'>]><r>&e;</r>"
PADDING = b"<!--" + b"x" * 70_000 + b"-->"  # past every window a byte search looks at

BODIES = {
    "plain": ENTITY_DOC.encode(),
    "utf16": ("<?xml version='1.0' encoding='utf-16'?>" + ENTITY_DOC).encode("utf-16"),
    "late": b"<?xml version='1.0'?>" + PADDING + ENTITY_DOC.encode(),
}


@pytest.mark.parametrize("kind", sorted(BODIES))
def test_sdmx_refuses_a_doctype_anywhere_in_any_encoding(kind: str) -> None:
    with pytest.raises(AdapterError, match="DOCTYPE"):
        sdmx._safe_xml(BODIES[kind])


@pytest.mark.parametrize("kind", sorted(BODIES))
def test_vcb_feed_refuses_a_doctype(kind: str) -> None:
    with pytest.raises(AdapterError, match="DOCTYPE"):
        vcb.parse_xml(BODIES[kind])


@pytest.mark.parametrize("kind", sorted(BODIES))
def test_workbook_part_refuses_a_doctype(kind: str) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("xl/workbook.xml", BODIES[kind])
        archive.writestr("xl/_rels/workbook.xml.rels", b"<Relationships/>")
    with pytest.raises(AdapterError, match="DOCTYPE"):
        common.Workbook(buffer.getvalue(), "test", max_part=1_000_000)


def test_ordinary_xml_still_parses() -> None:
    root = sdmx._safe_xml(b"<?xml version='1.0'?><r><c a='1'/></r>")
    assert root.tag == "r" and root[0].get("a") == "1"
