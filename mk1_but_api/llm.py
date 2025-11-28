import google.generativeai as genai
import traceback
import json
import re
from config import GEMINI_API_KEY

genai.configure(api_key=GEMINI_API_KEY)

class LLMBackend:
    """
    A wrapper for making calls to the Gemini API.
    """
    def __init__(self, model_name="gemini-2.0-flash"):
        self.model = genai.GenerativeModel(model_name)

    def call(self, system: str, prompt: str, temperature=0.7) -> dict:
        """
        Calls the Gemini API.
        Returns a dictionary (if JSON is parsed) OR a string (if plain text).
        """
        try:
            # Combine system and user prompts for Gemini
            full_prompt = f"{system}\n\n{prompt}"
            
            response = self.model.generate_content(
                full_prompt,
                generation_config=genai.types.GenerationConfig(
                    candidate_count=1,
                    max_output_tokens=2048,
                    temperature=temperature,
                )
            )
            
            raw_text = response.text.strip()
            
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
