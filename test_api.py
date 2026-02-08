import requests

url = "http://192.168.2.24:8000/generate"

data = {
    "prompt" : "whats the weather?"
}

r = requests.post(url, json=data)

print(r.json()["response"])