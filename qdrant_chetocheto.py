
from collections import defaultdict, Counter
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

target_hashes = {
    "6a975103db6c618b1f019f9543d12ca2",
    "9ee91833df3da34e75d04c541ba1c9f3"
}

documents = defaultdict(list)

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
        file_hash = payload.get("file_hash")

        if file_hash in target_hashes:
            documents[file_hash].append(payload)

    if offset is None:
        break


for file_hash in sorted(target_hashes):

    elements = documents[file_hash]

    print("\n" + "=" * 60)
    print("DOCUMENT:", file_hash)
    print("TOTAL ELEMENTS:", len(elements))

    if not elements:
        print("No elements found")
        continue

    types = Counter(
        e.get("element_type", "unknown")
        for e in elements
    )

    print("\nELEMENT TYPES:")
    for element_type, count in types.items():
        print(f"  {element_type}: {count}")

    pages = set()
    for e in elements:
        original = e.get("original_element") or {}
        page = original.get("page_idx")
        if page is not None:
            pages.add(page)

    print("\nUNIQUE PAGES:", len(pages))
    if pages:
        print("PAGE RANGE:", min(pages), "-", max(pages))

    print("\nTEXT EXAMPLES:")

    count = 0

    for e in elements:
        original = e.get("original_element") or {}
        text = original.get("text")

        if text:
            print("-", text[:250])
            count += 1

        if count >= 5:
            break
