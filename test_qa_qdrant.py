from qdrant_client import QdrantClient
from collections import Counter, defaultdict
import json

client = QdrantClient(url="http://localhost:6333")
COLLECTION = "Test"

offset = None
total_points = 0

payload_key_counts = Counter()
element_type_counts = Counter()
file_hash_counts = Counter()

qa_examples = []
sample_payloads = []

while True:
    points, offset = client.scroll(
        collection_name=COLLECTION,
        limit=500,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    for point in points:
        total_points += 1
        payload = point.payload or {}

        payload_key_counts.update(payload.keys())

        if payload.get("element_type"):
            element_type_counts[payload["element_type"]] += 1

        if payload.get("file_hash"):
            file_hash_counts[payload["file_hash"]] += 1

        # Ищем точки с Q&A-полями
        if any(
            key in payload
            for key in [
                "question",
                "answer",
                "evidence_pages",
                "evidence_sources",
                "answer_format",
                "doc_type"
            ]
        ):
            qa_examples.append({
                "point_id": str(point.id),
                "payload": payload
            })

        if len(sample_payloads) < 3:
            sample_payloads.append(payload)

    if offset is None:
        break


print("=" * 70)
print("TOTAL POINTS:", total_points)

print("\nTOP PAYLOAD KEYS:")
for key, count in payload_key_counts.most_common():
    print(f"{key}: {count}")

print("\nELEMENT TYPES:")
for key, count in element_type_counts.most_common():
    print(f"{key}: {count}")

print("\nUNIQUE FILE HASHES:", len(file_hash_counts))

print("\nQ&A POINTS FOUND:", len(qa_examples))

print("\nQ&A FIELD COUNTS:")
qa_fields = [
    "question",
    "answer",
    "evidence_pages",
    "evidence_sources",
    "answer_format",
    "doc_type"
]

for field in qa_fields:
    count = sum(
        1 for item in qa_examples
        if item["payload"].get(field) is not None
    )
    print(f"{field}: {count}")

print("\nQ&A EXAMPLES:")
for item in qa_examples[:3]:
    print("\nPoint ID:", item["point_id"])
    print(json.dumps(
        item["payload"],
        ensure_ascii=False,
        indent=2,
        default=str
    ))

print("\nSAMPLE PAYLOADS:")
for payload in sample_payloads:
    print(json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        default=str
    ))