
from datasets import load_dataset
from qdrant_client import QdrantClient
from collections import defaultdict
import json
import re

# ==========================================
# SETTINGS
# ==========================================

COLLECTION = "Test"

client = QdrantClient(url="http://localhost:6333")

# ==========================================
# 1. LOAD DATASET
# ==========================================

print("Loading MMLongBench-Doc...")

dataset = load_dataset(
    "yubo2333/MMLongBench-Doc",
    split="train"
)

print(f"Dataset rows: {len(dataset)}")

# Group questions by document
dataset_docs = defaultdict(list)

for item in dataset:
    dataset_docs[item["doc_id"]].append(item)

print(f"Unique documents: {len(dataset_docs)}")

# ==========================================
# 2. LOAD ALL QDRANT POINTS
# ==========================================

print("\nLoading Qdrant points...")

qdrant_points = []
offset = None

while True:
    points, offset = client.scroll(
        collection_name=COLLECTION,
        limit=500,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    qdrant_points.extend(points)

    if offset is None:
        break

print(f"Qdrant points: {len(qdrant_points)}")

# ==========================================
# 3. HELPER FUNCTIONS
# ==========================================

def flatten_payload(obj):
    """Convert nested payload into searchable text."""
    if isinstance(obj, dict):
        return " ".join(
            flatten_payload(v) for v in obj.values()
        )

    if isinstance(obj, (list, tuple)):
        return " ".join(flatten_payload(v) for v in obj)

    if obj is None:
        return ""

    return str(obj)


def normalize(text):
    text = str(text).lower().replace("\\", "/")
    return re.sub(r"\s+", " ", text).strip()


# ==========================================
# 4. INDEX QDRANT DATA
# ==========================================

indexed_points = []

for point in qdrant_points:
    payload = point.payload or {}

    indexed_points.append({
        "id": str(point.id),
        "file_hash": payload.get("file_hash"),
        "element_type": payload.get("element_type"),
        "element_index": payload.get("element_index"),
        "text": payload.get("text", ""),
        "payload": payload,
        "search_text": normalize(flatten_payload(payload))
    })

# ==========================================
# 5. MATCH DOCUMENTS
# ==========================================

document_matches = {}
question_matches = defaultdict(list)
answer_matches = defaultdict(list)

for doc_id, questions in dataset_docs.items():

    normalized_doc_id = normalize(doc_id)

    matched_points = []

    for point in indexed_points:
        if normalized_doc_id in point["search_text"]:
            matched_points.append(point)

    if matched_points:
        document_matches[doc_id] = matched_points

    # Check questions and answers separately
    for qa in questions:

        question = normalize(qa["question"])
        answer = normalize(qa["answer"])

        for point in matched_points:

            content = point["search_text"]

            if question and question in content:
                question_matches[doc_id].append({
                    "question": qa["question"],
                    "point_id": point["id"],
                    "file_hash": point["file_hash"]
                })

            if answer and answer in content:
                answer_matches[doc_id].append({
                    "answer": qa["answer"],
                    "point_id": point["id"],
                    "file_hash": point["file_hash"]
                })

# ==========================================
# 6. REPORT
# ==========================================

print("\n" + "=" * 70)
print("MMLONGBENCH-DOC / QDRANT AUDIT")
print("=" * 70)

print(f"Dataset documents: {len(dataset_docs)}")
print(f"Matched documents: {len(document_matches)}")
print(f"Missing documents: {len(dataset_docs) - len(document_matches)}")

print(f"\nTotal Q&A records: {len(dataset)}")
print(f"Questions matched: {sum(map(len, question_matches.values()))}")
print(f"Answers matched: {sum(map(len, answer_matches.values()))}")

print("\n" + "=" * 70)
print("DOCUMENT MATCH DETAILS")
print("=" * 70)

for doc_id, questions in dataset_docs.items():

    points = document_matches.get(doc_id, [])

    hashes = sorted(set(
        str(p["file_hash"])
        for p in points
        if p["file_hash"]
    ))

    q_matches = question_matches.get(doc_id, [])
    a_matches = answer_matches.get(doc_id, [])

    print(f"\nDOCUMENT: {doc_id}")
    print(f"Dataset Q&A: {len(questions)}")
    print(f"Qdrant points: {len(points)}")
    print(f"File hashes: {hashes}")
    print(f"Questions found: {len(q_matches)}")
    print(f"Answers found: {len(a_matches)}")

    if points:
        print("STATUS: DOCUMENT FOUND")
    else:
        print("STATUS: DOCUMENT NOT FOUND")

# ==========================================
# 7. CHECK Q&A PAYLOAD FIELDS
# ==========================================

print("\n" + "=" * 70)
print("Q&A PAYLOAD STRUCTURE")
print("=" * 70)

for point in indexed_points:
    payload = point["payload"]

    if any(
        key in payload
        for key in ["question", "answer", "evidence_pages",
                    "evidence_sources", "answer_format"]
    ):
        print("\nPoint ID:", point["id"])
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        break

# ==========================================
# 8. SUMMARY
# ==========================================

missing = [
    doc_id for doc_id in dataset_docs
    if doc_id not in document_matches
]

print("\n" + "=" * 70)
print("MISSING DOCUMENTS")
print("=" * 70)

for doc_id in missing:
    print(doc_id)

print("\nAUDIT FINISHED")
