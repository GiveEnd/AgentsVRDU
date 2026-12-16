from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

# Информация о коллекции
info = client.get_collection("Test")

print("VECTOR CONFIG:")
print(info.config.params.vectors)

# Получаем пример существующего документа
points, _ = client.scroll(
    collection_name="Test",
    limit=1,
    with_payload=True,
    with_vectors=False
)

print("\nEXAMPLE PAYLOAD:")
print(points[0].payload)