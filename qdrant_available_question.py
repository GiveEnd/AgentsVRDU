
from qdrant_client import QdrantClient
from collections import Counter

client = QdrantClient(url="http://localhost:6333")
COLLECTION = "Test"

counts = Counter()
examples = {}
offset = None

while True:
    points, offset = client.scroll(
        collection_name=COLLECTION,
        limit=500,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    for p in points:
        payload = p.payload or {}
        element_type = payload.get("element_type", "unknown")

        counts[element_type] += 1

        if element_type not in examples:
            examples[element_type] = payload

    if offset is None:
        break

print("\nALL ELEMENT TYPES")
print("=" * 50)

for element_type, count in counts.most_common():
    print(f"{element_type}: {count}")

print("\nCOLLECTION VECTOR CONFIG")
info = client.get_collection(COLLECTION)
print(info.config.params.vectors)