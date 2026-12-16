
import ast
import pandas as pd

from collections import defaultdict
from datasets import load_dataset
from qdrant_client import QdrantClient


COLLECTION = "Test"
MAPPING_CSV = "document_comparison.csv"

client = QdrantClient(url="http://localhost:6333")

# --------------------------------------------------
# 1. Загружаем исходные данные
# --------------------------------------------------

mapping = pd.read_csv(MAPPING_CSV)

ds = load_dataset(
    "yubo2333/MMLongBench-Doc",
    split="train"
)


def parse_list(value):
    """Преобразует строковое представление списка в Python list."""
    if value is None:
        return []

    try:
        result = ast.literal_eval(value)
        return result if isinstance(result, list) else []
    except (ValueError, SyntaxError, TypeError):
        return []


# --------------------------------------------------
# 2. Строим mapping filename -> MD5
# --------------------------------------------------

filename_to_hash = {}

for _, row in mapping.iterrows():
    filename = str(row["filename"])
    md5 = str(row["md5"]).strip()

    filename_to_hash[filename] = md5


# --------------------------------------------------
# 3. Собираем страницы и chunks из Qdrant
# --------------------------------------------------

hash_pages = defaultdict(set)
hash_chunks = defaultdict(int)

offset = None

while True:
    points, offset = client.scroll(
        collection_name=COLLECTION,
        limit=500,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    for point in points:
        payload = point.payload or {}

        file_hash = payload.get("file_hash")

        if not file_hash:
            continue

        file_hash = str(file_hash)

        hash_chunks[file_hash] += 1

        # Вариант 1: page_idx на верхнем уровне
        page_idx = payload.get("page_idx")

        if page_idx is not None:
            hash_pages[file_hash].add(int(page_idx))

        # Вариант 2: page_idx внутри original_element
        original = payload.get("original_element") or {}

        page_idx = original.get("page_idx")

        if page_idx is not None:
            hash_pages[file_hash].add(int(page_idx))

    if offset is None:
        break


# --------------------------------------------------
# 4. Группируем Q&A по документам
# --------------------------------------------------

dataset_docs = defaultdict(list)

for qa_index, item in enumerate(ds):
    dataset_docs[item["doc_id"]].append({
        "qa_index": qa_index,
        "question": item["question"],
        "answer": item["answer"],
        "evidence_pages": parse_list(item["evidence_pages"]),
        "evidence_sources": parse_list(item["evidence_sources"]),
        "answer_format": item["answer_format"],
        "doc_type": item["doc_type"]
    })


# --------------------------------------------------
# 5. Проверяем соответствие страниц
# --------------------------------------------------

results = []

for filename, qa_items in dataset_docs.items():

    md5 = filename_to_hash.get(filename)

    if md5 is None:
        qdrant_pages = set()
        chunks = 0
    else:
        qdrant_pages = hash_pages.get(md5, set())
        chunks = hash_chunks.get(md5, 0)

    for qa in qa_items:

        evidence = set(
            int(page) for page in qa["evidence_pages"]
        )

        # Гипотеза A: нумерация совпадает
        exact_matches = evidence & qdrant_pages

        # Гипотеза B: evidence_pages на 1 больше page_idx
        shifted_matches = {
            page for page in evidence
            if page - 1 in qdrant_pages
        }

        all_exact = (
            bool(evidence)
            and evidence.issubset(qdrant_pages)
        )

        all_shifted = (
            bool(evidence)
            and all(page - 1 in qdrant_pages for page in evidence)
        )

        results.append({
            "qa_index": qa["qa_index"],
            "filename": filename,
            "md5": md5,
            "chunks": chunks,
            "question": qa["question"],
            "answer": qa["answer"],
            "evidence_pages": str(sorted(evidence)),
            "evidence_sources": str(qa["evidence_sources"]),
            "answer_format": qa["answer_format"],
            "qdrant_pages_count": len(qdrant_pages),
            "exact_matched_pages": str(sorted(exact_matches)),
            "shifted_matched_pages": str(sorted(shifted_matches)),
            "all_pages_exact": all_exact,
            "all_pages_shifted": all_shifted,
            "document_found": chunks > 0
        })


# --------------------------------------------------
# 6. Сохраняем подробный отчёт
# --------------------------------------------------

report = pd.DataFrame(results)

report.to_csv(
    "mmlongbench_evidence_audit.csv",
    index=False
)


# --------------------------------------------------
# 7. Общая статистика
# --------------------------------------------------

print("=" * 70)
print("EVIDENCE AUDIT")
print("=" * 70)

print("Total QA records:", len(report))

print(
    "QA with document in Qdrant:",
    report["document_found"].sum()
)

print(
    "QA with all evidence pages matched exactly:",
    report["all_pages_exact"].sum()
)

print(
    "QA with all evidence pages matched with -1 offset:",
    report["all_pages_shifted"].sum()
)

print(
    "QA with no evidence pages:",
    (report["evidence_pages"] == "[]").sum()
)

print("\nDOCUMENTS WITHOUT QDRANT MATCH:")

missing = report[
    ~report["document_found"]
]["filename"].drop_duplicates()

for filename in missing:
    print(filename)


print("\nFIRST 20 QA RESULTS:")

print(
    report[
        [
            "filename",
            "evidence_pages",
            "qdrant_pages_count",
            "exact_matched_pages",
            "shifted_matched_pages",
            "all_pages_exact",
            "all_pages_shifted"
        ]
    ].head(20).to_string(index=False)
)

print("\nSaved: mmlongbench_evidence_audit.csv")
