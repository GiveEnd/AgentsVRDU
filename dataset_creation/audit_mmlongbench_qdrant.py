"""
Read-only audit: MMLongBench-Doc <-> Qdrant collection Test.

Install:
    pip install qdrant-client datasets pandas

Before running:
    1. Set QDRANT_URL / QDRANT_API_KEY if needed.
    2. Set MAPPING_CSV to the existing CSV with columns:
       filename, filepath, md5, status, qdrant_chunks
       (the mapping created earlier).
    3. Set LOCAL_PDF_DIR only if you want to calculate MD5 from PDFs
       when the mapping CSV has no usable MD5.

This script DOES NOT write to or modify Qdrant.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from qdrant_client import QdrantClient


# --------------------------- CONFIGURATION ---------------------------

QDRANT_URL = "http://localhost:6333"
QDRANT_API_KEY = None
COLLECTION = "Test"

DATASET_ID = "yubo2333/MMLongBench-Doc"
DATASET_SPLIT = "train"

# Reuse the mapping CSV produced in the previous matching step.
MAPPING_CSV = Path("mmlongbench_qdrant_audit.csv")

# Optional fallback: directory containing the original PDFs.
# Leave as None if the mapping CSV already contains MD5 hashes.
LOCAL_PDF_DIR = None  # Example: Path("/data/MMLongBench-Doc/documents")

OUTPUT_DIR = Path("mmlongbench_audit")
SCROLL_BATCH_SIZE = 1000


# ------------------------------ HELPERS ------------------------------

def norm_filename(value: Any) -> str:
    return Path(str(value).replace("\\", "/")).name.strip().lower()


def parse_list_field(value: Any) -> list:
    """Parse HF stringified lists safely; preserve already parsed lists."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, float) and pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "nan"}:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, (list, tuple)):
            return list(parsed)
        return [parsed]
    except (ValueError, SyntaxError):
        return [text]


def parse_page_indices(value: Any) -> list[int]:
    result = []
    for item in parse_list_field(value):
        try:
            result.append(int(item))
        except (TypeError, ValueError):
            continue
    return sorted(set(result))


def is_not_answerable(answer: Any, answer_format: Any) -> bool:
    answer_text = str(answer).strip().lower()
    fmt = str(answer_format).strip().lower()
    return answer_text == "not answerable" or fmt == "none"


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


# -------------------------- LOAD MAPPING -----------------------------

def load_filename_to_md5() -> dict[str, str]:
    mapping: dict[str, str] = {}

    if MAPPING_CSV.exists():
        df = pd.read_csv(MAPPING_CSV)
        required = {"filename", "md5"}
        if not required.issubset(df.columns):
            raise ValueError(
                f"{MAPPING_CSV} must contain columns {sorted(required)}; "
                f"found {list(df.columns)}"
            )

        for _, row in df.iterrows():
            filename = norm_filename(row["filename"])
            md5 = str(row["md5"]).strip().lower()
            if filename and md5 and md5 not in {"nan", "none"}:
                mapping[filename] = md5

        print(f"[OK] Mapping CSV loaded: {len(mapping)} filenames")
        return mapping

    if LOCAL_PDF_DIR is not None:
        pdf_dir = Path(LOCAL_PDF_DIR)
        if not pdf_dir.exists():
            raise FileNotFoundError(f"LOCAL_PDF_DIR does not exist: {pdf_dir}")

        for path in pdf_dir.rglob("*.pdf"):
            mapping[norm_filename(path.name)] = md5_file(path)

        print(f"[OK] MD5 calculated for {len(mapping)} local PDFs")
        return mapping

    raise FileNotFoundError(
        f"Mapping CSV not found: {MAPPING_CSV}\n"
        "Set MAPPING_CSV to the existing mapping file, or set LOCAL_PDF_DIR."
    )


# ---------------------------- LOAD DATA ------------------------------

def load_hf_dataset() -> pd.DataFrame:
    print(f"[LOAD] Hugging Face dataset: {DATASET_ID}")
    ds = load_dataset(DATASET_ID, split=DATASET_SPLIT)
    df = ds.to_pandas()

    expected = {
        "doc_id", "doc_type", "question", "answer",
        "evidence_pages", "evidence_sources", "answer_format"
    }
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing expected fields: {sorted(missing)}")

    df["doc_id_norm"] = df["doc_id"].map(norm_filename)
    df["evidence_pages_parsed"] = df["evidence_pages"].map(parse_page_indices)
    df["evidence_sources_parsed"] = df["evidence_sources"].map(parse_list_field)
    df["not_answerable"] = df.apply(
        lambda r: is_not_answerable(r["answer"], r["answer_format"]), axis=1
    )
    df.insert(0, "question_id", [f"mmlongbench_{i:04d}" for i in range(len(df))])

    print(f"[OK] Loaded QA rows: {len(df)}")
    print(f"[OK] Unique doc_id: {df['doc_id_norm'].nunique()}")
    return df


def load_qdrant_inventory() -> tuple[set[str], dict[str, dict]]:
    print(f"[CONNECT] Qdrant: {QDRANT_URL}, collection={COLLECTION}")
    client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

    collection_info = client.get_collection(COLLECTION)
    print(f"[OK] Collection status: {collection_info.status}")

    file_hashes: set[str] = set()
    inventory: dict[str, dict] = defaultdict(
        lambda: {
            "points": 0,
            "pages": set(),
            "element_types": Counter(),
            "points_by_page": defaultdict(list),
            "bbox_count": 0,
            "img_paths": defaultdict(set),
        }
    )

    offset = None
    total_points = 0

    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION,
            limit=SCROLL_BATCH_SIZE,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            payload = point.payload or {}
            file_hash = payload.get("file_hash")
            if not file_hash:
                continue

            file_hash = str(file_hash)
            file_hashes.add(file_hash)
            item = inventory[file_hash]
            item["points"] += 1
            total_points += 1

            element_type = payload.get("element_type", "UNKNOWN")
            item["element_types"][str(element_type)] += 1

            page_idx = payload.get("page_idx")
            if page_idx is not None:
                try:
                    page_idx = int(page_idx)
                    item["pages"].add(page_idx)
                    item["points_by_page"][page_idx].append({
                        "point_id": str(point.id),
                        "element_index": payload.get("element_index"),
                        "element_type": element_type,
                        "has_bbox": payload.get("bbox") is not None,
                        "img_path": payload.get("img_path"),
                    })
                    if payload.get("bbox") is not None:
                        item["bbox_count"] += 1
                    if payload.get("img_path"):
                        item["img_paths"][page_idx].add(str(payload["img_path"]))
                except (TypeError, ValueError):
                    pass

        if next_offset is None:
            break
        offset = next_offset

    print(f"[OK] Scrolled points with file_hash: {total_points}")
    print(f"[OK] Unique file_hash: {len(file_hashes)}")
    return file_hashes, inventory


# ----------------------------- AUDIT ---------------------------------

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filename_to_md5 = load_filename_to_md5()
    qa = load_hf_dataset()
    qdrant_hashes, inventory = load_qdrant_inventory()

    qa["file_hash"] = qa["doc_id_norm"].map(filename_to_md5)
    qa["mapping_found"] = qa["file_hash"].notna()
    qa["qdrant_match"] = qa["file_hash"].isin(qdrant_hashes)

    # Document-level mapping report.
    docs = (
        qa[["doc_id", "doc_id_norm", "file_hash", "mapping_found", "qdrant_match"]]
        .drop_duplicates(subset=["doc_id_norm"])
        .copy()
    )
    docs["qdrant_points"] = docs["file_hash"].map(
        lambda h: inventory.get(h, {}).get("points", 0) if pd.notna(h) else 0
    )
    docs["qdrant_page_count"] = docs["file_hash"].map(
        lambda h: len(inventory.get(h, {}).get("pages", set())) if pd.notna(h) else 0
    )
    docs.to_csv(OUTPUT_DIR / "document_mapping_audit.csv", index=False)

    # Question-level evidence audit.
    audit_rows = []
    for _, row in qa.iterrows():
        file_hash = row["file_hash"]
        matched = bool(row["qdrant_match"])
        qdoc = inventory.get(file_hash, {}) if matched else {}
        q_pages = set(qdoc.get("pages", set()))
        evidence_pages = row["evidence_pages_parsed"]

        # Test both conventions. Do not silently choose one.
        exact_hits = sorted(set(evidence_pages) & q_pages)
        minus_one_pages = [p - 1 for p in evidence_pages if p > 0]
        minus_one_hits = sorted(set(minus_one_pages) & q_pages)

        exact_full = bool(evidence_pages) and len(exact_hits) == len(set(evidence_pages))
        minus_one_full = (
            bool(evidence_pages)
            and len(minus_one_hits) == len(set(minus_one_pages))
        )

        # Candidate Qdrant elements for both possible page-index conventions.
        exact_elements = []
        minus_one_elements = []
        for page in exact_hits:
            exact_elements.extend(qdoc.get("points_by_page", {}).get(page, []))
        for page in minus_one_hits:
            minus_one_elements.extend(qdoc.get("points_by_page", {}).get(page, []))

        audit_rows.append({
            "question_id": row["question_id"],
            "doc_id": row["doc_id"],
            "file_hash": file_hash,
            "mapping_found": bool(row["mapping_found"]),
            "qdrant_match": matched,
            "question": row["question"],
            "answer": row["answer"],
            "answer_format": row["answer_format"],
            "not_answerable": bool(row["not_answerable"]),
            "evidence_pages": safe_json(evidence_pages),
            "evidence_sources": safe_json(row["evidence_sources_parsed"]),
            "qdrant_page_count": len(q_pages),
            "qdrant_min_page_idx": min(q_pages) if q_pages else None,
            "qdrant_max_page_idx": max(q_pages) if q_pages else None,
            "exact_page_hits": safe_json(exact_hits),
            "exact_page_full_coverage": exact_full,
            "minus_one_page_hits": safe_json(minus_one_hits),
            "minus_one_page_full_coverage": minus_one_full,
            "exact_candidate_element_count": len(exact_elements),
            "minus_one_candidate_element_count": len(minus_one_elements),
            "exact_candidate_point_ids": safe_json(
                [x["point_id"] for x in exact_elements]
            ),
            "minus_one_candidate_point_ids": safe_json(
                [x["point_id"] for x in minus_one_elements]
            ),
        })

    q_audit = pd.DataFrame(audit_rows)
    q_audit.to_csv(OUTPUT_DIR / "question_evidence_audit.csv", index=False)

    # Evidence source and answer format distributions.
    source_counter = Counter()
    for values in qa["evidence_sources_parsed"]:
        source_counter.update(str(x) for x in values)

    pd.DataFrame(
        [{"evidence_source": k, "count": v} for k, v in source_counter.most_common()]
    ).to_csv(OUTPUT_DIR / "evidence_sources_distribution.csv", index=False)

    qa["answer_format"].value_counts(dropna=False).rename_axis(
        "answer_format"
    ).reset_index(name="count").to_csv(
        OUTPUT_DIR / "answer_format_distribution.csv", index=False
    )

    qa["doc_type"].value_counts(dropna=False).rename_axis(
        "doc_type"
    ).reset_index(name="count").to_csv(
        OUTPUT_DIR / "doc_type_distribution.csv", index=False
    )

    # Element types actually present on evidence pages (both conventions reported).
    evidence_element_types = Counter()
    for _, row in qa.iterrows():
        if not row["qdrant_match"]:
            continue
        qdoc = inventory.get(row["file_hash"], {})
        pages = row["evidence_pages_parsed"]
        for page in pages:
            for element in qdoc.get("points_by_page", {}).get(page, []):
                evidence_element_types[str(element["element_type"])] += 1

    pd.DataFrame([
        {"element_type": k, "candidate_elements_on_exact_pages": v}
        for k, v in evidence_element_types.most_common()
    ]).to_csv(OUTPUT_DIR / "evidence_page_element_types_exact.csv", index=False)

    # Save normalized matched QA records, preserving original benchmark fields.
    normalized_path = OUTPUT_DIR / "matched_qa_normalized.jsonl"
    with normalized_path.open("w", encoding="utf-8") as f:
        for _, row in qa[qa["qdrant_match"]].iterrows():
            record = {
                "question_id": row["question_id"],
                "doc_id": row["doc_id"],
                "file_hash": row["file_hash"],
                "doc_type": row["doc_type"],
                "question": row["question"],
                "answer": row["answer"],
                "evidence_pages": row["evidence_pages_parsed"],
                "evidence_sources": row["evidence_sources_parsed"],
                "answer_format": row["answer_format"],
                "not_answerable": bool(row["not_answerable"]),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # Summary.
    matched_docs = docs["qdrant_match"].sum()
    matched_questions = qa["qdrant_match"].sum()
    matched_q = q_audit[q_audit["qdrant_match"]]
    answerable_q = matched_q[~matched_q["not_answerable"]]
    with_evidence = matched_q[
        matched_q["evidence_pages"].map(lambda x: x != "[]")
    ]

    summary = {
        "dataset": DATASET_ID,
        "split": DATASET_SPLIT,
        "collection": COLLECTION,
        "dataset_questions": int(len(qa)),
        "dataset_unique_documents": int(qa["doc_id_norm"].nunique()),
        "qdrant_unique_file_hashes": int(len(qdrant_hashes)),
        "documents_with_filename_md5_mapping": int(docs["mapping_found"].sum()),
        "documents_matched_to_qdrant": int(matched_docs),
        "questions_matched_to_qdrant": int(matched_questions),
        "questions_unmatched_to_qdrant": int(len(qa) - matched_questions),
        "matched_not_answerable_questions": int(matched_q["not_answerable"].sum()),
        "matched_answerable_questions": int(len(answerable_q)),
        "matched_questions_with_nonempty_evidence_pages": int(len(with_evidence)),
        "exact_index_full_page_coverage": int(
            matched_q["exact_page_full_coverage"].sum()
        ),
        "minus_one_index_full_page_coverage": int(
            matched_q["minus_one_page_full_coverage"].sum()
        ),
        "matched_questions_with_zero_qdrant_pages": int(
            (matched_q["qdrant_page_count"] == 0).sum()
        ),
        "warning": (
            "Page-index convention is not automatically selected. "
            "Compare exact_page_full_coverage and minus_one_page_full_coverage "
            "and manually inspect examples before preparing training data."
        ),
    }

    with (OUTPUT_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 68)
    print("AUDIT SUMMARY")
    print("=" * 68)
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nReports saved to: {OUTPUT_DIR.resolve()}")
    print("Qdrant was accessed in read-only mode; no points were modified.")


if __name__ == "__main__":
    main()
