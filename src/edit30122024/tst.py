import requests
import json

url = "http://localhost:8002/chat_completion"
headers = {"Content-Type": "application/json"}
data = {
  "messages": [
    # {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of Lithuania?"},
  ],
  "temperature": 0.8
}

response = requests.post(url, headers=headers, data=json.dumps(data))

if response.status_code == 200:
  print(response.json())
else:
  print(f"Error: {response.status_code}")
  print(response.text)