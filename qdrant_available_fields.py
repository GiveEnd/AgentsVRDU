
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")
COLLECTION = "Test"

info = client.get_collection(COLLECTION)

print("POINTS COUNT:", info.points_count)
print("VECTORS:", info.config.params.vectors)

points, _ = client.scroll(
    collection_name=COLLECTION,
    limit=10,
    with_payload=True,
    with_vectors=False
)

for p in points:
    print("\nPOINT ID:", p.id)
    print("PAYLOAD:")
    for key, value in (p.payload or {}).items():
        print(f"  {key}: {str(value)[:300]}")
