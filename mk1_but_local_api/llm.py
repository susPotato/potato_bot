from openai import OpenAI
import traceback
import json
import re
from config import LOCAL_LLM_URL

class LLMBackend:
    """
    A wrapper for making calls to a local LLM via LM Studio (OpenAI compatible).
    """
    def __init__(self, model_name="local-model"):
        # LM Studio works with any non-empty API key
        self.client = OpenAI(base_url=LOCAL_LLM_URL, api_key="lm-studio")
        self.model_name = model_name

    def call(self, system: str, prompt: str, temperature=0.7) -> dict:
        """
        Calls the Local LLM API.
        Returns a dictionary (if JSON is parsed) OR a string (if plain text).
        """
        try:
            # Prepare messages for Chat Completion
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ]
            
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                temperature=temperature,
                # max_tokens=2048, # Optional, let's keep it if needed or rely on model defaults
            )
            
            raw_text = response.choices[0].message.content.strip()
            
            # 1. Try to extract JSON object using regex
            json_match = re.search(r'\{.*\}', raw_text, re.DOTALL)
            
            text_to_parse = raw_text
            if json_match:
                text_to_parse = json_match.group(0)
            
            # 2. Try to parse as JSON
            try:
                parsed = json.loads(text_to_parse)
                return parsed
            except json.JSONDecodeError:
                # 3. Fallback: If JSON parsing fails, assume it's just a chat message.
                # We return the RAW text directly (not wrapped).
                # main.py will handle the string.
                print(f"DEBUG: LLM returned plain text: {raw_text[:30]}...")
                return raw_text

        except Exception as e:
            print(f"❌ Error in LLM call: {str(e)}")
            # traceback.print_exc() # Disable full traceback to reduce noise
            return {"error": f"Critical LLM failure: {str(e)}"}
