
import ast
import re
from pathlib import Path
from collections import defaultdict

import pandas as pd
from datasets import load_dataset
from qdrant_client import QdrantClient
from tqdm import tqdm


# ============================================================
# CONFIG
# ============================================================

QDRANT_URL = "http://localhost:6333"
COLLECTION = "Test"

DATASET_NAME = "yubo2333/MMLongBench-Doc"
DATASET_SPLIT = "train"

# Существующая таблица сопоставления:
# doc_id, doc_id_norm, file_hash, mapping_found,
# qdrant_match, qdrant_points, qdrant_page_count
MAPPING_CSV = Path("/home/vladimir/Рабочий стол/Code/AgentsVRDU/mmlongbench_audit/document_mapping_audit.csv")

OUTPUT_DIR = Path("mmlongbench_qa_audit")
OUTPUT_DIR.mkdir(exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def normalize_doc_id(value):
    """Нормализация имени документа."""
    if value is None:
        return ""

    value = str(value).strip().replace("\\", "/")
    value = value.split("/")[-1]

    return value.casefold()


def is_filled(value):
    """Проверка заполненности поля."""
    if value is None:
        return False

    if isinstance(value, float) and pd.isna(value):
        return False

    return str(value).strip() not in ("", "nan", "None")


# ============================================================
# 1. LOAD DOCUMENT MAPPING
# ============================================================

print("=" * 70)
print("1. LOADING DOCUMENT MAPPING")
print("=" * 70)

if not MAPPING_CSV.exists():
    raise FileNotFoundError(
        f"Mapping CSV not found: {MAPPING_CSV.resolve()}"
    )

mapping_df = pd.read_csv(MAPPING_CSV, dtype=str).fillna("")

required_columns = {"doc_id", "file_hash"}

missing = required_columns - set(mapping_df.columns)

if missing:
    raise ValueError(f"Missing columns in mapping CSV: {missing}")

mapping_df["doc_id_norm"] = mapping_df["doc_id"].apply(
    normalize_doc_id
)

print(f"Mapping rows: {len(mapping_df)}")
print(f"Unique document names: {mapping_df['doc_id_norm'].nunique()}")
print(f"Unique hashes: {mapping_df['file_hash'].nunique()}")


# ============================================================
# 2. LOAD DOCUMENTS FROM QDRANT
# ============================================================

print("\n" + "=" * 70)
print("2. READING QDRANT")
print("=" * 70)

client = QdrantClient(url=QDRANT_URL)

collection_info = client.get_collection(COLLECTION)

print(f"Collection: {COLLECTION}")
print(f"Points: {collection_info.points_count}")

qdrant_docs = defaultdict(
    lambda: {
        "points": 0,
        "pages": set(),
        "element_types": defaultdict(int),
    }
)

offset = None

while True:

    points, offset = client.scroll(
        collection_name=COLLECTION,
        limit=500,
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

        doc = qdrant_docs[file_hash]

        doc["points"] += 1

        page_idx = payload.get("page_idx")

        if page_idx is not None:
            doc["pages"].add(page_idx)

        element_type = payload.get("element_type")

        if element_type:
            doc["element_types"][element_type] += 1

    if offset is None:
        break


print(f"Unique Qdrant documents: {len(qdrant_docs)}")


# ============================================================
# 3. LOAD HUGGING FACE DATASET
# ============================================================

print("\n" + "=" * 70)
print("3. LOADING MMLONGBENCH-DOC")
print("=" * 70)

dataset = load_dataset(
    DATASET_NAME,
    split=DATASET_SPLIT
)

hf_df = dataset.to_pandas()

hf_df["doc_id_norm"] = hf_df["doc_id"].apply(
    normalize_doc_id
)

print(f"Dataset rows: {len(hf_df)}")
print(f"Unique dataset documents: {hf_df['doc_id_norm'].nunique()}")

print("\nDataset columns:")
print(list(hf_df.columns))


# ============================================================
# 4. INDEX QUESTIONS BY DOCUMENT
# ============================================================

questions_by_doc = {
    doc_id: group.copy()
    for doc_id, group in hf_df.groupby("doc_id_norm")
}


# file_hash -> document names
hash_to_docs = defaultdict(set)

for _, row in mapping_df.iterrows():

    file_hash = str(row["file_hash"]).strip()
    doc_id = row["doc_id_norm"]

    if file_hash and doc_id:
        hash_to_docs[file_hash].add(doc_id)


# ============================================================
# 5. AUDIT EACH QDRANT DOCUMENT
# ============================================================

print("\n" + "=" * 70)
print("4. MATCHING QDRANT DOCUMENTS WITH QA")
print("=" * 70)

summary = []
matched_questions = []
unmatched = []

FIELDS = [
    "doc_type",
    "question",
    "answer",
    "evidence_pages",
    "evidence_sources",
    "answer_format",
]

for file_hash, qdrant_info in tqdm(qdrant_docs.items()):

    doc_ids = sorted(hash_to_docs.get(file_hash, []))

    if not doc_ids:

        unmatched.append({
            "file_hash": file_hash,
            "qdrant_points": qdrant_info["points"],
            "qdrant_page_count": len(qdrant_info["pages"]),
            "reason": "No document mapping",
        })

        continue

    for doc_id in doc_ids:

        questions = questions_by_doc.get(
            doc_id,
            pd.DataFrame(columns=hf_df.columns)
        )

        question_count = len(questions)

        # Поля, заполненные в исходных QA-записях
        field_counts = {}

        for field in FIELDS:

            if question_count:
                field_counts[field] = sum(
                    is_filled(value)
                    for value in questions[field]
                )
            else:
                field_counts[field] = 0

        doc_types = (
            sorted(
                questions["doc_type"].dropna().unique().tolist()
            )
            if question_count else []
        )

        summary.append({

            "doc_id": doc_id,
            "file_hash": file_hash,

            "qdrant_points": qdrant_info["points"],
            "qdrant_page_count": len(qdrant_info["pages"]),

            "dataset_match": question_count > 0,
            "question_count": question_count,

            "doc_type": " | ".join(map(str, doc_types)),

            "doc_type_count": field_counts["doc_type"],
            "question_count_filled": field_counts["question"],
            "answer_count_filled": field_counts["answer"],
            "evidence_pages_count": field_counts["evidence_pages"],
            "evidence_sources_count": field_counts["evidence_sources"],
            "answer_format_count": field_counts["answer_format"],

            # В официальной схеме этого поля нет
            "question_type_available": False,

            "element_types": str(
                dict(qdrant_info["element_types"])
            ),

        })

        # Сохраняем каждую исходную QA-запись
        for _, qa in questions.iterrows():

            record = qa.to_dict()

            record["qdrant_file_hash"] = file_hash
            record["qdrant_points"] = qdrant_info["points"]

            matched_questions.append(record)


# ============================================================
# 6. SAVE REPORTS
# ============================================================

print("\n" + "=" * 70)
print("5. SAVING REPORTS")
print("=" * 70)

summary_df = pd.DataFrame(summary)
questions_df = pd.DataFrame(matched_questions)
unmatched_df = pd.DataFrame(unmatched)

summary_path = OUTPUT_DIR / "qdrant_document_qa_summary.csv"
questions_path = OUTPUT_DIR / "qdrant_matched_questions.csv"
unmatched_path = OUTPUT_DIR / "qdrant_unmatched_documents.csv"

summary_df.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)

questions_df.to_csv(
    questions_path,
    index=False,
    encoding="utf-8-sig"
)

unmatched_df.to_csv(
    unmatched_path,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 7. STATISTICS
# ============================================================

total_docs = len(qdrant_docs)

matched_docs = (
    summary_df["file_hash"].nunique()
    if not summary_df.empty else 0
)

docs_with_questions = (
    summary_df.loc[
        summary_df["question_count"] > 0,
        "file_hash"
    ].nunique()
    if not summary_df.empty else 0
)

total_questions = len(questions_df)

print("\n" + "=" * 70)
print("FINAL RESULTS")
print("=" * 70)

print(f"Qdrant documents:             {total_docs}")
print(f"Documents with mapping:       {matched_docs}")
print(f"Documents without mapping:    {len(unmatched_df)}")
print(f"Documents with QA:            {docs_with_questions}")
print(f"Documents without QA:         {matched_docs - docs_with_questions}")
print(f"Matched QA records:           {total_questions}")

if not summary_df.empty:

    print("\nFIELD COVERAGE:")

    for field in FIELDS:

        column = {
            "doc_type": "doc_type_count",
            "question": "question_count_filled",
            "answer": "answer_count_filled",
            "evidence_pages": "evidence_pages_count",
            "evidence_sources": "evidence_sources_count",
            "answer_format": "answer_format_count",
        }[field]

        print(
            f"{field:20s}: "
            f"{summary_df[column].sum()} / "
            f"{summary_df['question_count'].sum()}"
        )

print("\nReports saved:")

print(summary_path)
print(questions_path)
print(unmatched_path)

print("\nAUDIT COMPLETED")
