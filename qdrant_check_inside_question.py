
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")
COLLECTION = "Test"

found = []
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
        text = str(payload.get("text", ""))

        if "Question:" in text or "Answer:" in text:
            found.append({
                "point_id": str(point.id),
                "file_hash": payload.get("file_hash"),
                "element_type": payload.get("element_type"),
                "element_index": payload.get("element_index"),
                "text": text
            })

    if offset is None:
        break


print("Найдено элементов:", len(found))
print("=" * 100)

for item in found:
    print("\n" + "-" * 100)
    print("Point ID:", item["point_id"])
    print("File hash:", item["file_hash"])
    print("Element type:", item["element_type"])
    print("Element index:", item["element_index"])
    print("Text:")
    print(item["text"])
