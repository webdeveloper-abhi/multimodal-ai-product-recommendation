
import requests

url = "http://127.0.0.1:5000/api/recommend"

with open("data/raw/fashion/images/10000.jpg", "rb") as image:

    files = {
        "image": ("10000.jpg", image, "image/jpeg")
    }

    data = {
        "caption": "A white casual skirt for women",
        "top_k": 5,
        "image_weight": 0.7,
        "text_weight": 0.3
    }

    response = requests.post(
        url,
        files=files,
        data=data
    )

print("Status code:", response.status_code)
print(response.json())
