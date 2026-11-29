"""Build the separate textbook corpus/index, retaining page and source provenance."""
import argparse
from pathlib import Path
import re

from .common import ProtocolError, config, digest, require_revision, write_json
from .retrieve_rules import windows, encode_windows


def page_passages(pages, tokenizer, first_page=1, last_page=None):
    """Page-local 128/32 windows; raw token IDs avoid decode/re-tokenize drift."""
    result = []
    last_page = last_page or len(pages)
    if not 1 <= first_page <= last_page <= len(pages):
        raise ProtocolError("Invalid textbook page range")
    for number in range(first_page, last_page + 1):
        text = pages[number - 1]
        # Remove standalone page numbers; preserve wording and page provenance.
        text = re.sub(r"(?m)^\s*\d+\s*$", "", text).strip()
        if not text:
            continue
        for chunk in windows(text, tokenizer, 128, 32):
            result.append({"rule_id": f"K{number:04}-{chunk['window_id']:04}", "text": chunk["text"],
                           "page": number, "start_token": chunk["start_token"],
                           "end_token": chunk["end_token"], "input_ids": chunk["input_ids"]})
    if len(result) < 4:
        raise ProtocolError("Textbook must provide at least four nonempty passages")
    return result


def build(source_config, retrieval_config, generator_config, output):
    from pypdf import PdfReader
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer
    source = config(source_config)
    cfg, gen = config(retrieval_config), config(generator_config)
    require_revision(cfg["embedding_model_revision"])
    require_revision(gen["model_revision"])
    pdf = Path(source["path"])
    actual_hash = digest(pdf.read_bytes())
    if not source.get("sha256") or actual_hash != source["sha256"]:
        raise ProtocolError("Textbook SHA-256 differs from the configured source")
    pages = [page.extract_text() or "" for page in PdfReader(pdf).pages]
    encoder = SentenceTransformer(cfg["embedding_model"], revision=cfg["embedding_model_revision"], device="cpu")
    tokenizer = AutoTokenizer.from_pretrained(gen["tokenizer_name"], revision=gen["model_revision"])
    passages = page_passages(pages, encoder.tokenizer, source["first_page"], source["last_page"])
    vectors = encode_windows(encoder, passages)
    if vectors.shape[1] != cfg["embedding_dimension"]:
        raise ProtocolError("Knowledge embedding dimension mismatch")
    counts = {r["rule_id"]: {"encoder_tokens": len(r["input_ids"]),
                             "generator_tokens": len(tokenizer.encode(r["text"], add_special_tokens=False))}
              for r in passages}
    # Same ranker and query window encoder as rules; rule_id is a generic candidate ID.
    index = {"kind": "knowledge", "rules": [{k: v for k, v in r.items() if k != "input_ids"} for r in passages],
             "vectors": vectors.tolist(), "token_counts": counts, "config": cfg,
             "rules_sha256": actual_hash, "source": source,
             "generator_tokenizer": gen["tokenizer_name"], "generator_revision": gen["model_revision"]}
    write_json(output, index)
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="configs/knowledge.yaml")
    parser.add_argument("--retrieval-config", default="configs/retrieval.yaml")
    parser.add_argument("--generator-config", default="configs/generator.yaml")
    parser.add_argument("--output", default="data/processed/knowledge_index.json")
    args = parser.parse_args()
    index = build(args.source, args.retrieval_config, args.generator_config, args.output)
    print(f"Textbook: {len(index['rules'])} passages -> {args.output}")


if __name__ == "__main__":
    main()
