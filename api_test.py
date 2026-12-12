import os
import requests
from dotenv import load_dotenv

load_dotenv()

ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY")

url = "https://api.unsplash.com/search/photos"

params = {
    "query": "artificial intelligence",
    "per_page": 5,
    "orientation": "landscape"
}

headers = {
    "Authorization": f"Client-ID {ACCESS_KEY}"
}

response = requests.get(
    url,
    params=params,
    headers=headers
)

data = response.json()

for photo in data.get("results", []):
    print("Photographer:", photo["user"]["name"])
    print("Image URL:", photo["urls"]["regular"])
    print("Photo page:", photo["links"]["html"])
    print("-" * 50)