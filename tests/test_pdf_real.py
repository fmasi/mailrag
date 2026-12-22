"""The other PDF tests mock pypdf and the handlers swallow its errors, so an API
break in a pypdf upgrade would pass unnoticed. This one reads a real file."""

from __future__ import annotations

import unittest

from src.attachments.extract.handlers.pdf import _pdf_text
from src.indexing.attachment_chunking import _chunk_pdf


def _one_page_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


class TestRealPdf(unittest.TestCase):
    def test_text_layer_is_read_by_the_handler_and_the_chunker(self):
        data = _one_page_pdf("synthetic invoice total")
        self.assertIn("synthetic invoice total", _pdf_text(data))
        chunks = _chunk_pdf(data, 500, lambda s: len(s.split()))
        self.assertEqual(chunks, ["synthetic invoice total"])
