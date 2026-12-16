
import os
import hashlib
import csv
from collections import defaultdict
from qdrant_client import QdrantClient

# ==========================================
# НАСТРОЙКИ
# ==========================================

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "Test"

# Укажи путь к папке с 134 PDF
PDF_FOLDER = r"/home/vladimir/Рабочий стол/Code/AgentsVRDU/data/raw/mmlongbench/documents"

OUTPUT_CSV = "document_comparison.csv"


# ==========================================
# 1. Подключение к Qdrant
# ==========================================

client = QdrantClient(url=QDRANT_URL)

collection_info = client.get_collection(COLLECTION_NAME)

print("Qdrant connected")
print("Points:", collection_info.points_count)


# ==========================================
# 2. Получаем уникальные file_hash
# ==========================================

qdrant_hashes = set()

offset = None

while True:
    points, offset = client.scroll(
        collection_name=COLLECTION_NAME,
        limit=1000,
        offset=offset,
        with_payload=["file_hash"],
        with_vectors=False
    )

    for point in points:
        file_hash = point.payload.get("file_hash")

        if file_hash:
            qdrant_hashes.add(file_hash)

    if offset is None:
        break

print("\nUnique Qdrant documents:", len(qdrant_hashes))


# ==========================================
# 3. Вычисляем MD5 PDF
# ==========================================

def calculate_md5(filepath):
    md5 = hashlib.md5()

    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)

    return md5.hexdigest()


local_pdfs = []

for root, dirs, files in os.walk(PDF_FOLDER):
    for filename in files:

        if not filename.lower().endswith(".pdf"):
            continue

        filepath = os.path.join(root, filename)

        file_hash = calculate_md5(filepath)

        local_pdfs.append({
            "filename": filename,
            "filepath": filepath,
            "md5": file_hash
        })


print("Local PDF files:", len(local_pdfs))


# ==========================================
# 4. Сравнение
# ==========================================

matched = []
not_in_qdrant = []

for pdf in local_pdfs:

    if pdf["md5"] in qdrant_hashes:
        status = "MATCH"
        matched.append(pdf)
    else:
        status = "NOT_IN_QDRANT"
        not_in_qdrant.append(pdf)

# Hashes in Qdrant without a matching local PDF
local_hashes = {pdf["md5"] for pdf in local_pdfs}

qdrant_without_pdf = qdrant_hashes - local_hashes


# ==========================================
# 5. Вывод результатов
# ==========================================

print("\n========== RESULTS ==========")

print("Local PDFs:", len(local_pdfs))
print("Qdrant documents:", len(qdrant_hashes))
print("Matched:", len(matched))
print("PDF not in Qdrant:", len(not_in_qdrant))
print("Qdrant documents without local PDF:", len(qdrant_without_pdf))


print("\n========== PDF NOT IN QDRANT ==========")

for pdf in not_in_qdrant:
    print(pdf["filename"], pdf["md5"])


print("\n========== QDRANT WITHOUT LOCAL PDF ==========")

for file_hash in sorted(qdrant_without_pdf):
    print(file_hash)


# ==========================================
# 6. Сохраняем CSV
# ==========================================

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "filename",
        "filepath",
        "md5",
        "status"
    ])

    for pdf in local_pdfs:
        status = (
            "MATCH"
            if pdf["md5"] in qdrant_hashes
            else "NOT_IN_QDRANT"
        )

        writer.writerow([
            pdf["filename"],
            pdf["filepath"],
            pdf["md5"],
            status
        ])

print("\nReport saved:", OUTPUT_CSV)
