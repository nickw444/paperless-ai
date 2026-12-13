"""Download all Paperless document metadata + OCR text into evals/data/corpus.jsonl."""

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

DATA = Path(__file__).parent / "data"


def get_all(session: requests.Session, base: str, endpoint: str, params: dict) -> list[dict]:
    out, url, p = [], f"{base}/api/{endpoint}/", dict(params, page_size=100)
    while url:
        r = session.get(url, params=p, timeout=60)
        r.raise_for_status()
        d = r.json()
        out += d["results"]
        url, p = d.get("next"), None
    return out


def main() -> None:
    load_dotenv(Path(__file__).parent.parent / ".env")
    base = os.environ["PAPERLESS_URL"]
    s = requests.Session()
    s.headers["Authorization"] = f"Token {os.environ['PAPERLESS_API_TOKEN']}"
    DATA.mkdir(exist_ok=True)
    taxonomy = {
        e: get_all(s, base, e, {})
        for e in ["tags", "document_types", "correspondents", "storage_paths", "custom_fields"]
    }
    (DATA / "taxonomy.json").write_text(json.dumps(taxonomy, indent=1))
    docs = get_all(s, base, "documents", {"ordering": "id"})
    with (DATA / "corpus.jsonl").open("w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    print(f"{len(docs)} documents")


if __name__ == "__main__":
    main()
