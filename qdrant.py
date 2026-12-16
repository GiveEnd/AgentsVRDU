from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

collection = "Test"

unique_hashes = set()
offset = None

while True:
    records, offset = client.scroll(
        collection_name=collection,
        limit=1000,
        offset=offset,
        with_payload=["file_hash"],
        with_vectors=False
    )

    for point in records:
        file_hash = point.payload.get("file_hash")
        if file_hash:
            unique_hashes.add(file_hash)

    if offset is None:
        break

print("Unique documents:", len(unique_hashes))