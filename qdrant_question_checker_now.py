from collections import Counter, defaultdict
import re

# Счётчики
element_types = Counter()
payload_keys = Counter()
field_counts = Counter()
field_examples = defaultdict(list)
text_markers = Counter()
marker_examples = defaultdict(list)

total_points = 0

def inspect_value(value, path=""):
    """Рекурсивно проверяем поля payload, включая вложенные структуры."""
    if isinstance(value, dict):
        for key, child in value.items():
            key_lower = str(key).lower()
            current_path = f"{path}.{key}" if path else str(key)

            payload_keys[current_path] += 1

            if key_lower in ("question", "answer"):
                field_counts[key_lower] += 1
                if len(field_examples[key_lower]) < 5:
                    field_examples[key_lower].append(
                        (current_path, str(child)[:500])
                    )

            inspect_value(child, current_path)

    elif isinstance(value, list):
        for child in value:
            inspect_value(child, path)

    elif isinstance(value, str):
        # Ищем явные текстовые маркеры, а не просто слова в тексте PDF
        patterns = {
            "Question:": r"(?im)^\s*question\s*:",
            "Answer:": r"(?im)^\s*answer\s*:",
        }

        for label, pattern in patterns.items():
            if re.search(pattern, value):
                text_markers[label] += 1
                if len(marker_examples[label]) < 5:
                    marker_examples[label].append(
                        (path, value[:700])
                    )


# Читаем всю коллекцию постранично
offset = None

while True:
    points, next_offset = client.scroll(
        collection_name=COLLECTION,
        limit=1000,
        offset=offset,
        with_payload=True,
        with_vectors=False
    )

    if not points:
        break

    for point in points:
        total_points += 1
        payload = point.payload or {}

        element_types[payload.get("element_type", "NO_TYPE")] += 1

        inspect_value(payload)

    if next_offset is None:
        break

    offset = next_offset


print("TOTAL POINTS:", total_points)

print("\nELEMENT TYPES")
print("=" * 50)
for key, count in element_types.most_common():
    print(f"{key}: {count}")

print("\nEXACT QUESTION / ANSWER FIELDS")
print("=" * 50)
print("question fields:", field_counts["question"])
print("answer fields:", field_counts["answer"])

for key, examples in field_examples.items():
    print(f"\n{key.upper()} EXAMPLES:")
    for path, value in examples:
        print(f"Path: {path}")
        print(f"Value: {value}\n")

print("\nTEXT MARKERS")
print("=" * 50)
for key, count in text_markers.items():
    print(f"{key}: {count}")

for key, examples in marker_examples.items():
    print(f"\n{key} EXAMPLES:")
    for path, value in examples:
        print(f"Path: {path}")
        print(value)
        print("-" * 50)
