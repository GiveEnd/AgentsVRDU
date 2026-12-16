
import os
import hashlib
import csv
from collections import Counter

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue, FilterSelector


# ==========================================
# НАСТРОЙКИ
# ==========================================

QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "Test"

PDF_FOLDER = (
    r"/home/vladimir/Рабочий стол/Code/AgentsVRDU/"
    r"data/raw/mmlongbench/documents"
)

OUTPUT_CSV = "document_comparison.csv"

# False = только проверка, без удаления
# True = разрешить удаление после подтверждения
DELETE_EXTRA_DOCUMENTS = False


# ==========================================
# 1. ПОДКЛЮЧЕНИЕ К QDRANT
# ==========================================

client = QdrantClient(url=QDRANT_URL)

collection_info = client.get_collection(COLLECTION_NAME)

print("Qdrant connected")
print("Collection:", COLLECTION_NAME)
print("Points:", collection_info.points_count)


# ==========================================
# 2. ПОЛУЧАЕМ ВСЕ ДОКУМЕНТЫ ИЗ QDRANT
# ==========================================

qdrant_hash_counts = Counter()
points_without_hash = 0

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

        payload = point.payload or {}
        file_hash = payload.get("file_hash")

        if file_hash:
            qdrant_hash_counts[file_hash] += 1
        else:
            points_without_hash += 1

    if offset is None:
        break


qdrant_hashes = set(qdrant_hash_counts.keys())

print("\nUnique Qdrant documents:", len(qdrant_hashes))
print("Points without file_hash:", points_without_hash)


# ==========================================
# 3. ВЫЧИСЛЯЕМ MD5 ЛОКАЛЬНЫХ PDF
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


local_hashes = {pdf["md5"] for pdf in local_pdfs}

print("\nLocal PDF files:", len(local_pdfs))


# ==========================================
# 4. СРАВНЕНИЕ
# ==========================================

matched = []
not_in_qdrant = []

for pdf in local_pdfs:

    if pdf["md5"] in qdrant_hashes:
        matched.append(pdf)
    else:
        not_in_qdrant.append(pdf)


# Документы в Qdrant без локального PDF
qdrant_without_pdf = qdrant_hashes - local_hashes


# ==========================================
# 5. ПЕЧАТАЕМ РЕЗУЛЬТАТЫ
# ==========================================

print("\n========== RESULTS ==========")

print("Local PDFs:", len(local_pdfs))
print("Qdrant documents:", len(qdrant_hashes))
print("Matched:", len(matched))
print("PDF not in Qdrant:", len(not_in_qdrant))
print("Qdrant without local PDF:", len(qdrant_without_pdf))
print("Points without file_hash:", points_without_hash)


print("\n========== PDF NOT IN QDRANT ==========")

for pdf in not_in_qdrant:
    print(pdf["filename"], pdf["md5"])


print("\n========== QDRANT WITHOUT LOCAL PDF ==========")

for file_hash in sorted(qdrant_without_pdf):

    print(
        file_hash,
        "| chunks:",
        qdrant_hash_counts[file_hash]
    )


# ==========================================
# 6. СОХРАНЯЕМ CSV ОТЧЁТ
# ==========================================

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "filename",
        "filepath",
        "md5",
        "status",
        "qdrant_chunks"
    ])

    for pdf in local_pdfs:

        file_hash = pdf["md5"]

        status = (
            "MATCH"
            if file_hash in qdrant_hashes
            else "NOT_IN_QDRANT"
        )

        writer.writerow([
            pdf["filename"],
            pdf["filepath"],
            file_hash,
            status,
            qdrant_hash_counts.get(file_hash, 0)
        ])

    for file_hash in sorted(qdrant_without_pdf):

        writer.writerow([
            "",
            "",
            file_hash,
            "EXTRA_IN_QDRANT",
            qdrant_hash_counts[file_hash]
        ])

    if points_without_hash:
        writer.writerow([
            "",
            "",
            "",
            "MISSING_FILE_HASH",
            points_without_hash
        ])

print("\nReport saved:", OUTPUT_CSV)


# ==========================================
# 7. УДАЛЕНИЕ ЛИШНИХ ДОКУМЕНТОВ
# ==========================================

if not DELETE_EXTRA_DOCUMENTS:

    print("\n========== DRY RUN ==========")
    print("Deletion is DISABLED.")
    print("Review the CSV before enabling deletion.")

else:

    if points_without_hash:
        print("\nERROR: Some points have no file_hash.")
        print("Deletion cancelled for safety.")

    elif not qdrant_without_pdf:

        print("\nNo extra documents found.")

    else:

        print("\n========== DELETION PLAN ==========")

        total_to_delete = sum(
            qdrant_hash_counts[h]
            for h in qdrant_without_pdf
        )

        print("Documents to delete:", len(qdrant_without_pdf))
        print("Chunks to delete:", total_to_delete)

        # Предварительная проверка количества точек
        for file_hash in sorted(qdrant_without_pdf):

            qdrant_filter = Filter(
                must=[
                    FieldCondition(
                        key="file_hash",
                        match=MatchValue(value=file_hash)
                    )
                ]
            )

            actual_count = client.count(
                collection_name=COLLECTION_NAME,
                count_filter=qdrant_filter,
                exact=True
            ).count

            expected_count = qdrant_hash_counts[file_hash]

            if actual_count != expected_count:
                raise RuntimeError(
                    f"Count mismatch for {file_hash}: "
                    f"expected {expected_count}, got {actual_count}. "
                    "Deletion aborted."
                )

        print("\nAll documents passed pre-deletion checks.")

        confirmation = input(
            "\nTo permanently delete these documents, "
            "type DELETE: "
        )

        if confirmation == "DELETE":

            deleted_documents = 0
            deleted_points = 0

            for file_hash in sorted(qdrant_without_pdf):

                count = qdrant_hash_counts[file_hash]

                qdrant_filter = Filter(
                    must=[
                        FieldCondition(
                            key="file_hash",
                            match=MatchValue(value=file_hash)
                        )
                    ]
                )

                client.delete(
                    collection_name=COLLECTION_NAME,
                    points_selector=FilterSelector(
                        filter=qdrant_filter
                    ),
                    wait=True
                )

                remaining = client.count(
                    collection_name=COLLECTION_NAME,
                    count_filter=qdrant_filter,
                    exact=True
                ).count

                if remaining != 0:
                    raise RuntimeError(
                        f"Deletion verification failed: {file_hash}. "
                        f"Remaining points: {remaining}"
                    )

                deleted_documents += 1
                deleted_points += count

                print(
                    "Deleted:",
                    file_hash,
                    "| chunks:",
                    count
                )

            print("\n========== DELETION COMPLETE ==========")
            print("Deleted documents:", deleted_documents)
            print("Deleted points:", deleted_points)

            # ==================================
            # 8. ФИНАЛЬНАЯ ПРОВЕРКА
            # ==================================

            final_hashes = set()
            final_offset = None

            while True:

                points, final_offset = client.scroll(
                    collection_name=COLLECTION_NAME,
                    limit=1000,
                    offset=final_offset,
                    with_payload=["file_hash"],
                    with_vectors=False
                )

                for point in points:

                    file_hash = (point.payload or {}).get("file_hash")

                    if file_hash:
                        final_hashes.add(file_hash)

                if final_offset is None:
                    break

            final_extra = final_hashes - local_hashes
            final_missing = local_hashes - final_hashes

            print("\n========== FINAL VERIFICATION ==========")

            print("Local unique documents:", len(local_hashes))
            print("Qdrant documents:", len(final_hashes))
            print("Matched:", len(final_hashes & local_hashes))
            print("Extra documents:", len(final_extra))
            print("Missing documents:", len(final_missing))
            print("Total Qdrant points:", client.count(
                collection_name=COLLECTION_NAME,
                exact=True
            ).count)

            if not final_extra:
                print("\nSUCCESS: No extra documents in Qdrant!")

            if final_missing:
                print("\nSome local PDFs are still missing:")
                for file_hash in sorted(final_missing):
                    print(file_hash)

        else:

            print("\nDeletion cancelled by user.")
