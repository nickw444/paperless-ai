"""Pick a stratified evaluation sample and download its files.

Writes evals/data/sample.json (doc ids) and
evals/data/files/<id>/{original.*,archive.pdf,page-N.png}.
"""

import json
import os
import random
from pathlib import Path

import pymupdf
import requests
from dotenv import load_dotenv

DATA = Path(__file__).parent / "data"
SEED = 20261208
TARGET = 150
SEMANTIC_TAGS = {3, 4, 5, 8, 9, 12, 13}
FAILED_TAG = 16
MAX_PAGES = 3


def choose(docs: list[dict]) -> list[int]:
    rng = random.Random(SEED)
    pool = [d for d in docs if FAILED_TAG not in d["tags"]]
    rng.shuffle(pool)
    chosen: dict[int, dict] = {}

    def top_up(pred, n):
        have = sum(1 for d in chosen.values() if pred(d))
        for d in pool:
            if have >= n:
                return
            if d["id"] not in chosen and pred(d):
                chosen[d["id"]] = d
                have += 1

    top_up(lambda d: d["mime_type"].startswith("image/"), 12)
    top_up(lambda d: len((d["content"] or "").strip()) < 20, 6)
    top_up(lambda d: d["mime_type"] == "message/rfc822", 20)
    for t in [None, 1, 2, 3, 4, 5, 6, 7, 8, 9]:
        top_up(lambda d, t=t: d["document_type"] == t, 8)
    for sp in [None, 1, 2, 3, 4]:
        top_up(lambda d, sp=sp: d["storage_path"] == sp, 12)
    for tag in SEMANTIC_TAGS:
        top_up(lambda d, tag=tag: tag in d["tags"], 10)
    top_up(lambda d: d["correspondent"] is None, 5)
    top_up(lambda d: True, TARGET)
    return sorted(chosen)


def download(session: requests.Session, base: str, doc: dict) -> None:
    out = DATA / "files" / str(doc["id"])
    out.mkdir(parents=True, exist_ok=True)
    ext = doc["original_file_name"].rsplit(".", 1)[-1].lower()
    orig = out / f"original.{ext}"
    if not orig.exists():
        r = session.get(f"{base}/api/documents/{doc['id']}/download/", params={"original": "true"})
        r.raise_for_status()
        orig.write_bytes(r.content)
    archive = out / "archive.pdf"
    if doc.get("archived_file_name") and not archive.exists():
        r = session.get(f"{base}/api/documents/{doc['id']}/download/")
        if r.ok and r.headers.get("content-type", "").startswith("application/pdf"):
            archive.write_bytes(r.content)
    # Page images for vision models.
    if doc["mime_type"].startswith("image/"):
        src = pymupdf.open(orig)
    elif archive.exists():
        src = pymupdf.open(archive)
    elif ext == "pdf":
        src = pymupdf.open(orig)
    else:
        return
    for i, page in enumerate(src):
        if i >= MAX_PAGES:
            break
        png = out / f"page-{i + 1}.png"
        if not png.exists():
            # ~150 dpi, capped so the long edge is <= 1600px
            zoom = min(150 / 72, 1600 / max(page.rect.width, page.rect.height))
            page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).save(png)


def main() -> None:
    load_dotenv(Path(__file__).parent.parent / ".env")
    base = os.environ["PAPERLESS_URL"]
    docs = [json.loads(line) for line in (DATA / "corpus.jsonl").open()]
    ids = choose(docs)
    (DATA / "sample.json").write_text(json.dumps(ids))
    s = requests.Session()
    s.headers["Authorization"] = f"Token {os.environ['PAPERLESS_API_TOKEN']}"
    by_id = {d["id"]: d for d in docs}
    for n, i in enumerate(ids):
        download(s, base, by_id[i])
        print(f"\r{n + 1}/{len(ids)}", end="", flush=True)
    print()


if __name__ == "__main__":
    main()
