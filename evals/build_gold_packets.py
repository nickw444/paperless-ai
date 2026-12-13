"""Write review packets for building reference ("gold") labels with a judge model."""

import json

from evals.common import DATA, load_corpus, page_images

BATCHES = 5
MAX_CHARS = 6000


def main() -> None:
    corpus = load_corpus()
    out = DATA / "gold" / "packets"
    out.mkdir(parents=True, exist_ok=True)
    guidance = corpus.options.model_dump(mode="json", exclude={"correspondents"}, exclude_none=True)
    (DATA / "gold" / "options.json").write_text(json.dumps(guidance, indent=1))
    (DATA / "gold" / "correspondents.txt").write_text(
        "\n".join(sorted(c.name for c in corpus.options.correspondents))
    )
    semantic_tags = {t.id for t in corpus.options.tags}
    for b in range(BATCHES):
        packets = []
        for doc_id in corpus.sample[b::BATCHES]:
            d = corpus.docs[doc_id]
            text = d["content"] or ""
            packets.append(
                {
                    "doc_id": doc_id,
                    "original_file_name": d["original_file_name"],
                    "mime_type": d["mime_type"],
                    "page_images": [str(p.resolve()) for p in page_images(doc_id)],
                    "existing_labels": {
                        "title": d["title"],
                        "document_date": d["created_date"],
                        "document_type": corpus.name("document_types", d["document_type"]),
                        "tags": sorted(
                            corpus.name("tags", t) for t in d["tags"] if t in semantic_tags
                        ),
                        "correspondent": corpus.name("correspondents", d["correspondent"]),
                        "storage_path": corpus.name("storage_paths", d["storage_path"]),
                    },
                    "ocr_text": text[:MAX_CHARS]
                    + (f"\n[truncated, {len(text)} chars total]" if len(text) > MAX_CHARS else ""),
                }
            )
        (out / f"batch-{b + 1}.json").write_text(json.dumps(packets, indent=1, ensure_ascii=False))
        print(f"batch-{b + 1}: {len(packets)} docs")


if __name__ == "__main__":
    main()
