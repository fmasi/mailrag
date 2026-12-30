"""Peak memory and speed of bge-m3 embedding at one batch size and token ceiling.

Embeds email bodies in windows of 256 texts, as ``build_contextual_index`` does.
Run one configuration per process, on an otherwise idle Mac, more than once:

    python -m scripts.eval.gen_synthetic_mail /tmp/mail 5000
    python -m scripts.eval.bench_embed_batch /tmp/mail --batch 32 --max-length 1280
    python -m scripts.eval.bench_embed_batch /tmp/mail --batch 8 --max-length 1280

Behind claim P5 in docs/CLAIMS.md. Loads the real model (~2 GB); needs no Qdrant.
"""

import argparse
import glob
import json
import os
import time

from scripts.eval._memprobe import Peak, footprint
from scripts.eval._paths import bootstrap

WINDOW = 256


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("corpus", help="directory of .eml files")
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--max-length", type=int, required=True)
    ap.add_argument("--limit", type=int, default=5000, help="number of messages")
    args = ap.parse_args()

    bootstrap()
    from src.data.loaders.mail_archive_x import MailArchiveXLoader
    from src.ingest.embedder import BgeM3Embedder

    files = sorted(glob.glob(os.path.join(args.corpus, "**", "*.eml"), recursive=True))
    emails = MailArchiveXLoader(eml_files=files[: args.limit], verbose=False).load()
    texts = [e.body or "" for e in emails]
    embedder = BgeM3Embedder(device="mps", use_fp16=True)
    embedder.encode(["warm up"], batch_size=1, max_length=16)
    idle = footprint()
    start = time.time()
    with Peak() as peak:
        for i in range(0, len(texts), WINDOW):
            embedder.encode(
                texts[i : i + WINDOW], batch_size=args.batch, max_length=args.max_length
            )
    seconds = time.time() - start
    print(
        json.dumps(
            {
                "batch": args.batch,
                "max_length": args.max_length,
                "texts": len(texts),
                "texts_per_s": round(len(texts) / seconds, 1),
                "loaded_idle_gb": round(idle / 1e9, 2),
                "peak_gb": round(peak.bytes / 1e9, 2),
            }
        )
    )


if __name__ == "__main__":
    main()
