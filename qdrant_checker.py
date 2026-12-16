
from qdrant_client import QdrantClient

client = QdrantClient(url="http://localhost:6333")

COLLECTION = "Test"

stats = {}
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

        file_hash = payload.get("file_hash")
        text = payload.get("text", "")

        if not file_hash:
            continue

        has_question = "Question:" in text
        has_answer = "Answer:" in text

        if not has_question and not has_answer:
            continue

        if file_hash not in stats:
            stats[file_hash] = {
                "questions": 0,
                "answers": 0,
                "both": 0,
                "qa_elements": 0
            }

        item = stats[file_hash]

        if has_question:
            item["questions"] += 1

        if has_answer:
            item["answers"] += 1

        if has_question and has_answer:
            item["both"] += 1

        item["qa_elements"] += 1

    if offset is None:
        break


print("\n" + "=" * 100)
print("СТАТИСТИКА Q&A ПО ДОКУМЕНТАМ")
print("=" * 100)

print(
    f"{'File hash':<34}"
    f"{'Questions':>12}"
    f"{'Answers':>12}"
    f"{'Both':>10}"
    f"{'Elements':>12}"
)

print("-" * 100)

total_questions = 0
total_answers = 0
total_both = 0
total_elements = 0

for file_hash, item in sorted(
    stats.items(),
    key=lambda x: x[1]["qa_elements"],
    reverse=True
):
    print(
        f"{file_hash:<34}"
        f"{item['questions']:>12}"
        f"{item['answers']:>12}"
        f"{item['both']:>10}"
        f"{item['qa_elements']:>12}"
    )

    total_questions += item["questions"]
    total_answers += item["answers"]
    total_both += item["both"]
    total_elements += item["qa_elements"]

print("-" * 100)
print(
    f"{'TOTAL':<34}"
    f"{total_questions:>12}"
    f"{total_answers:>12}"
    f"{total_both:>10}"
    f"{total_elements:>12}"
)

print("\nДокументов с Q&A:", len(stats))
