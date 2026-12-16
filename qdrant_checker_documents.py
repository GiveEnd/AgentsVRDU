from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

target_hashes = {
    "6a975103db6c618b1f019f9543d12ca2",
    "9ee91833df3da34e75d04c541ba1c9f3"
}

offset = None

while True:
    points, offset = client.scroll(
        collection_name="Test",
        limit=1000,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    for point in points:
        payload = point.payload or {}

        if payload.get("file_hash") in target_hashes:
            print("\n========== DOCUMENT ==========")
            print("Point ID:", point.id)
            print("File hash:", payload.get("file_hash"))
            print("Element type:", payload.get("element_type"))
            print("Element index:", payload.get("element_index"))
            print("Original element:", payload.get("original_element"))

    if offset is None:
        break