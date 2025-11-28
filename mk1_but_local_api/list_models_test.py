from openai import OpenAI
from config import LOCAL_LLM_URL

client = OpenAI(base_url=LOCAL_LLM_URL, api_key="lm-studio")

print("Listing available models from Local LLM:")
try:
    models = client.models.list()
    for m in models.data:
        print(f"- {m.id}")
except Exception as e:
    print(f"Error listing models: {e}")
