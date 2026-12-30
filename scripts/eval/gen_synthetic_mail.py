"""Write a synthetic mailbox of .eml files (made-up words and addresses, no real mail).

Body lengths follow a log-normal with a long tail; some messages are replies that
quote their parent, some carry HTML or attachments, like real mail does.

    python -m scripts.eval.gen_synthetic_mail OUT_DIR 5000
"""

import argparse
import io
import os
import random
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from email.utils import format_datetime

rng = random.Random()
SYL = [
    "ba",
    "ko",
    "ri",
    "ten",
    "mar",
    "lo",
    "vi",
    "sha",
    "du",
    "pen",
    "qua",
    "zor",
    "el",
    "ny",
    "tro",
    "gi",
]
VOCAB: list = []
PEOPLE: list = []


def words(k):
    return " ".join(rng.choice(VOCAB) for _ in range(k))


def para_text(total):
    out_, left = [], total
    while left > 0:
        k = min(left, rng.randint(8, 25))
        out_.append(words(k).capitalize() + ".")
        left -= k
    paras, i = [], 0
    while i < len(out_):
        j = rng.randint(2, 6)
        paras.append(" ".join(out_[i : i + j]))
        i += j
    return "\n\n".join(paras)


def minimal_pdf(pages):
    """Tiny text PDF, one content stream per page (Helvetica)."""
    objs = []
    kids = []
    font_id = 3
    objs.append(None)  # 1 catalog
    objs.append(None)  # 2 pages
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for text in pages:
        lines = [text[i : i + 80] for i in range(0, len(text), 80)]
        body = (
            "BT /F1 10 Tf 40 780 Td 12 TL "
            + " ".join(
                "(" + ln.replace("\\", "").replace("(", "").replace(")", "") + ") Tj T*"
                for ln in lines
            )
            + " ET"
        )
        stream = body.encode("latin-1", "replace")
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content_id = len(objs)
        objs.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents %d 0 R "
            b"/Resources << /Font << /F1 %d 0 R >> >> >>" % (content_id, font_id)
        )
        kids.append(len(objs))
    objs[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
    objs[1] = b"<< /Type /Pages /Count %d /Kids [%s] >>" % (
        len(kids),
        b" ".join(b"%d 0 R" % k for k in kids),
    )
    buf = io.BytesIO()
    buf.write(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(buf.tell())
        buf.write(b"%d 0 obj\n" % i + o + b"\nendobj\n")
    xref = buf.tell()
    buf.write(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1))
    for o in offs:
        buf.write(b"%010d 00000 n \n" % o)
    buf.write(
        b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    )
    return buf.getvalue()


def xlsx_bytes(rows, cols=8):
    import openpyxl

    wb = openpyxl.Workbook(write_only=True)
    ws = wb.create_sheet("Data")
    ws.append([f"col{c}" for c in range(cols)])
    for _ in range(rows):
        ws.append([rng.choice(VOCAB) if c % 2 else rng.randint(1, 10**6) for c in range(cols)])
    b = io.BytesIO()
    wb.save(b)
    return b.getvalue()


def docx_bytes(paras):
    import docx

    d = docx.Document()
    for i in range(paras):
        if i % 6 == 0:
            d.add_heading(words(4), level=1)
        d.add_paragraph(para_text(rng.randint(40, 120)))
    b = io.BytesIO()
    d.save(b)
    return b.getvalue()


def generate(out, n, seed):
    """Write *n* messages under *out*. The same seed gives the same text
    (MIME boundaries and the bytes of Office attachments still vary)."""
    rng.seed(seed)
    VOCAB[:] = ["".join(rng.choice(SYL) for _ in range(rng.randint(1, 4))) for _ in range(6000)]
    PEOPLE[:] = [f"person{i}@example{rng.randint(1, 40)}.test" for i in range(400)]
    t0 = datetime(2019, 1, 1, tzinfo=timezone.utc)
    prev = []
    for i in range(n):
        m = EmailMessage()
        sender = rng.choice(PEOPLE)
        m["From"] = sender
        m["To"] = ", ".join(rng.sample(PEOPLE, rng.randint(1, 5)))
        if rng.random() < 0.3:
            m["Cc"] = ", ".join(rng.sample(PEOPLE, rng.randint(1, 8)))
        mid = f"<{i}.{rng.getrandbits(48):x}@example.test>"
        m["Message-ID"] = mid
        m["Date"] = format_datetime(t0 + timedelta(minutes=7 * i))
        # body length: log-normal words, median ~110, long tail
        k = int(min(6000, max(5, rng.lognormvariate(4.7, 1.0))))
        body = para_text(k)
        if prev and rng.random() < 0.45:
            pmid, psub, pbody = rng.choice(prev[-200:])
            m["In-Reply-To"] = pmid
            m["References"] = pmid
            m["Subject"] = "Re: " + psub
            quoted = "\n".join("> " + ln for ln in pbody[:3000].split("\n"))
            body = body + f"\n\nOn some day, someone wrote:\n{quoted}"
            sub = psub
        else:
            sub = words(rng.randint(3, 9)).capitalize()
            m["Subject"] = sub
        if rng.random() < 0.15:
            m["List-Unsubscribe"] = "<mailto:unsub@example.test>"
        m.set_content(body)
        if rng.random() < 0.35:  # html alternative, as real mail often has
            m.add_alternative(
                "<html><body>" + body.replace("\n\n", "<p>") + "</body></html>", subtype="html"
            )
        r = rng.random()
        if r < 0.05:
            m.add_attachment(
                minimal_pdf([words(rng.randint(150, 400)) for _ in range(rng.randint(1, 8))]),
                maintype="application",
                subtype="pdf",
                filename=f"doc{i}.pdf",
            )
        elif r < 0.08:
            m.add_attachment(
                xlsx_bytes(rng.randint(20, 600)),
                maintype="application",
                subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                filename=f"sheet{i}.xlsx",
            )
        elif r < 0.11:
            m.add_attachment(
                docx_bytes(rng.randint(4, 30)),
                maintype="application",
                subtype="vnd.openxmlformats-officedocument.wordprocessingml.document",
                filename=f"memo{i}.docx",
            )
        elif r < 0.14:
            csv = "\n".join(
                ",".join(str(rng.randint(0, 99999)) for _ in range(6))
                for _ in range(rng.randint(20, 400))
            )
            m.add_attachment(
                csv.encode(), maintype="text", subtype="csv", filename=f"export{i}.csv"
            )
        elif r < 0.20:  # opaque binary (image-ish junk that no handler reads): size only
            m.add_attachment(
                rng.randbytes(rng.randint(20_000, 400_000)),
                maintype="application",
                subtype="octet-stream",
                filename=f"blob{i}.bin",
            )
        prev.append((mid, sub, body))
        d = os.path.join(out, f"{i // 1000:04d}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"m{i:07d}.eml"), "wb") as fh:
            fh.write(bytes(m))
    print(f"wrote {n} messages to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="directory to fill with .eml files")
    ap.add_argument("n", type=int, help="number of messages")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    generate(a.out, a.n, a.seed)
