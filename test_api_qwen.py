
import requests
import json

BASE_URL = "http://192.168.19.127:8888/v1"

payload = {
    "model": "Qwen/Qwen3-VL-32B-Thinking",
    "messages": [
        {
            "role": "user",
            "content": "Привет! Расскажи кратко, кто ты."
        }
    ],
    "max_tokens": 300,
    "temperature": 0.7
}

try:
    response = requests.post(
        f"{BASE_URL}/chat/completions",
        json=payload,
        timeout=120
    )

    print("HTTP:", response.status_code)
    response.raise_for_status()

    result = response.json()

    print("\nОтвет Qwen:")
    print(result["choices"][0]["message"]["content"])

    print("\nИспользование токенов:")
    print(json.dumps(
        result.get("usage", {}),
        indent=2,
        ensure_ascii=False
    ))

except requests.exceptions.RequestException as e:
    print("API ERROR:", e)
