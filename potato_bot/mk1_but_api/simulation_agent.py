import os
import time
from google import genai
from google.genai import types
from config import GEMINI_API_KEY

class TesterBot:
    def __init__(self, model_name="gemini-2.0-flash-exp"):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model_name = model_name

    def generate_reply(self, history_str: str) -> str:
        system_prompt = """
        You are a helpful, kind, and logical human user interacting with a robot named Sota.
        
        **Language:**
        You must speak in **JAPANESE** only.
        
        **Your Goal:**
        Sota is acting depressed/low-energy. You need to:
        1. Ask questions to figure out WHY he is sad.
        2. Once you know the cause, offer LOGIC and COMFORT to help him fix his perspective.
        3. Be patient but steer the conversation towards a resolution.
        
        **Rules:**
        - Keep your responses **VERY SHORT (1-2 sentences max)**. This is strict.
        - Act like a casual user chatting.
        - Do not be too pushy, but do not just accept "I'm sad" without asking why.
        - If Sota seems happy/grateful and says "Thank you" or resolves his issue, you can say goodbye or express happiness.
        
        **Output:**
        Just the text of your reply in Japanese.
        """
        
        full_prompt = f"{system_prompt}\n\n[Conversation History]\n{history_str}\n\nUser (You):"
        
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                ),
            )
            return response.text.strip()
        except Exception as e:
            print(f"Tester Agent Error: {e}")
            return "..."
