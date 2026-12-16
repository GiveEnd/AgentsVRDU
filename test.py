
from qdrant_client import QdrantClient
from collections import defaultdict, Counter
import json

client = QdrantClient(url="http://localhost:6333")
COLLECTION = "Test"

documents = defaultdict(lambda: {
    "total_elements": 0,
    "element_types": Counter(),
    "pages": set(),
    "tables": 0,
    "images": 0,
    "titles": 0,
    "text": 0,
    "experimental": 0
})

total_points = 0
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
        total_points += 1
        payload = point.payload or {}

        file_hash = payload.get("file_hash")
        if not file_hash:
            continue

        doc = documents[file_hash]

        doc["total_elements"] += 1

        element_type = payload.get("element_type", "unknown")
        doc["element_types"][element_type] += 1

        if element_type == "table":
            doc["tables"] += 1
        elif element_type == "image":
            doc["images"] += 1
        elif element_type == "title":
            doc["titles"] += 1
        elif element_type == "text":
            doc["text"] += 1

        if "page_idx" in payload:
            doc["pages"].add(payload["page_idx"])

        if payload.get("experimental") == "True":
            doc["experimental"] += 1

    if offset is None:
        break

print("=" * 70)
print("DOCUMENT INVENTORY")
print("=" * 70)

print("TOTAL POINTS:", total_points)
print("UNIQUE DOCUMENTS:", len(documents))

print("\nDOCUMENT SIZE DISTRIBUTION:")
sizes = Counter(
    doc["total_elements"] for doc in documents.values()
)

for size, count in sorted(sizes.items()):
    print(f"{size} elements: {count} documents")

print("\nELEMENT TYPE TOTALS:")
type_totals = Counter()

for doc in documents.values():
    type_totals.update(doc["element_types"])

for element_type, count in type_totals.most_common():
    print(f"{element_type}: {count}")

print("\nDOCUMENT SAMPLES:")
for file_hash, doc in list(documents.items())[:15]:
    print(json.dumps({
        "file_hash": file_hash,
        "total_elements": doc["total_elements"],
        "element_types": dict(doc["element_types"]),
        "unique_pages": len(doc["pages"]),
        "tables": doc["tables"],
        "images": doc["images"],
        "experimental": doc["experimental"]
    }, ensure_ascii=False, indent=2))

print("\nDONE")
