
from collections import defaultdict, Counter
from qdrant_client import QdrantClient
from datasets import load_dataset
import re

# -----------------------------
# 1. Загружаем MMLongBench-Doc
# -----------------------------

dataset = load_dataset("yubo2333/MMLongBench-Doc")["train"]

expected = defaultdict(list)

for row in dataset:
    expected[row["doc_id"]].append({
        "question": row["question"],
        "answer": row["answer"],
        "evidence_pages": row["evidence_pages"],
        "answer_format": row["answer_format"]
    })

print("Документов в датасете:", len(expected))
print("Всего Q&A:", len(dataset))

print("\nПримеры документов:")
for doc_id, questions in list(expected.items())[:5]:
    print(f"{doc_id}: {len(questions)} вопросов")


# -----------------------------
# 2. Получаем документы из Qdrant
# -----------------------------

client = QdrantClient(url="http://localhost:6333")
COLLECTION = "Test"

qdrant_hashes = set()
pdf_values = defaultdict(set)
payload_keys = Counter()

offset = None
total_points = 0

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
        if file_hash:
            qdrant_hashes.add(file_hash)

        # Собираем все ключи верхнего уровня
        payload_keys.update(payload.keys())

        # Ищем строки с именами PDF во всём payload
        def find_pdf_values(obj, path=""):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    new_path = f"{path}.{key}" if path else key
                    find_pdf_values(value, new_path)
            elif isinstance(obj, list):
                for i, value in enumerate(obj):
                    find_pdf_values(value, f"{path}[{i}]")
            elif isinstance(obj, str) and ".pdf" in obj.lower():
                pdf_values[path].add(obj)

        find_pdf_values(payload)

    if offset is None:
        break


# -----------------------------
# 3. Выводим структуру Qdrant
# -----------------------------

print("\nВсего точек Qdrant:", total_points)
print("Уникальных file_hash:", len(qdrant_hashes))

print("\nКлючи payload:")
for key, count in payload_keys.most_common():
    print(f"  {key}: {count}")

print("\nПоля, в которых найдены имена PDF:")
for path, values in pdf_values.items():
    print(f"\nПоле: {path}")
    for value in list(values)[:10]:
        print(" ", value)

# -----------------------------
# 4. Сводка по Q&A датасета
# -----------------------------

print("\n" + "=" * 70)
print("ОЖИДАЕМЫЕ Q&A ПО ДОКУМЕНТАМ")
print("=" * 70)

for doc_id, questions in sorted(
    expected.items(),
    key=lambda x: len(x[1]),
    reverse=True
):
    print(f"{doc_id:<45} {len(questions):>4} вопросов")
