
from qdrant_client import QdrantClient
from collections import defaultdict, Counter

client = QdrantClient(url="http://localhost:6333")
COLLECTION = "Test"

documents = defaultdict(list)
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
        file_hash = payload.get("file_hash")

        if file_hash:
            documents[file_hash].append(payload)

    if offset is None:
        break

print("Уникальных документов:", len(documents))

for file_hash, payloads in documents.items():
    element_types = Counter(
        p.get("element_type", "unknown")
        for p in payloads
    )

    print("\n" + "=" * 80)
    print("FILE HASH:", file_hash)
    print("TOTAL ELEMENTS:", len(payloads))
    print("ELEMENT TYPES:", dict(element_types))

    # Показываем пример структуры
    for p in payloads[:2]:
        print("\nPAYLOAD KEYS:", list(p.keys()))
        print("ELEMENT INDEX:", p.get("element_index"))
        print("ELEMENT TYPE:", p.get("element_type"))
        print("TEXT:", str(p.get("text", ""))[:300])
        print("ORIGINAL:", str(p.get("original_element", ""))[:500])
