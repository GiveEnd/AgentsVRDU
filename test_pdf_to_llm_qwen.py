
import os
import base64
import fitz
from openai import OpenAI

# ==========================================
# 1. Подключение к модели
# ==========================================

BASE_URL = "http://192.168.19.127:8888/v1"

client = OpenAI(
    base_url=BASE_URL,
    api_key="EMPTY"
)

MODEL = "Qwen/Qwen3-VL-32B-Thinking"


# ==========================================
# 2. PDF -> изображения страниц
# ==========================================

def pdf_to_images(pdf_path, max_pages=5, dpi=150):
    doc = fitz.open(pdf_path)

    images = []

    for page_index in range(min(len(doc), max_pages)):
        page = doc[page_index]

        pix = page.get_pixmap(
            matrix=fitz.Matrix(dpi / 72, dpi / 72),
            alpha=False
        )

        image_bytes = pix.tobytes("png")

        base64_image = base64.b64encode(
            image_bytes
        ).decode("utf-8")

        images.append({
            "page": page_index + 1,
            "base64": base64_image
        })

    doc.close()

    return images


# ==========================================
# 3. Отправка PDF и вопроса модели
# ==========================================

def ask_question(pdf_path, question):

    images = pdf_to_images(
        pdf_path,
        max_pages=5
    )

    content = [
        {
            "type": "text",
            "text": (
                "You are analyzing a PDF document. "
                "Answer the question using only the provided pages. "
                "If the information is not present, say so. "
                "Mention the page numbers supporting your answer.\n\n"
                f"Question: {question}"
            )
        }
    ]

    for image in images:
        content.append({
            "type": "text",
            "text": f"PDF page {image['page']}:"
        })

        content.append({
            "type": "image_url",
            "image_url": {
                "url": (
                    "data:image/png;base64,"
                    + image["base64"]
                )
            }
        })

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": content
            }
        ],
        temperature=0.1,
        max_tokens=3000
    )

    return response.choices[0].message.content


# ==========================================
# 4. Запуск эксперимента
# ==========================================

if __name__ == "__main__":

    PDF_PATH = "/home/vladimir/Рабочий стол/Code/AgentsVRDU/data/raw/mmlongbench/documents/3M_2018_10K.pdf"

    QUESTION = (
        "What are the main conclusions of this document? "
        "Explain them and identify the pages supporting your answer."
    )

    answer = ask_question(
        PDF_PATH,
        QUESTION
    )

    print("\n========== MODEL ANSWER ==========\n")
    print(answer)
