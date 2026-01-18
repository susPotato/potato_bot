import sys
import os
import shutil
from flask import Flask, render_template, request, jsonify
from typing import List

# Add the parent 'mk1' directory to the Python path to find our modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from llm import LLMBackend
from schemas import ConversationTurn

# --- Constants ---
_script_dir = os.path.dirname(os.path.abspath(__file__))
TEMPLATES_DIR = os.path.join(_script_dir, "..", "templates") # Keep for UI compatibility

# Using the new SDK for Gemini 3 as requested
from google import genai
from google.genai import types
from config import GEMINI_API_KEY
import re
import json

class Gemini3Backend:
    def __init__(self, model_name="gemini-2.5-flash"):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model_name = model_name

    def call(self, system: str, prompt: str, temperature=0.7) -> dict:
        full_prompt = f"{system}\n\n{prompt}"
        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    thinking_config=types.ThinkingConfig(
                        include_thoughts=True,
                        thinking_budget=-1
                    )
                ),
            )
            
            # Extract Text
            final_text = response.text or ""
            thought_text = ""
            
            # Parse parts
            try:
                if response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
                    for part in response.candidates[0].content.parts:
                        # Check strictly for thought
                        # Based on testing.py, part.thought is correct
                        if getattr(part, 'thought', False):
                            thought_text += (part.text or "") + "\n"
                        # else:
                        #     # It's an answer part, handled by response.text usually, or we could concat manually
                        #     pass

            except Exception as e:
                print(f"Thought parsing error: {e}")

            return {"response": final_text, "thought": thought_text.strip()}

        except Exception as e:
            print(f"Error in Gemini 3 call (New SDK): {e}")
            return {"response": f"Error: {e}", "thought": "Error calling model"}

# --- User Provided Prompt ---
SYSTEM_PROMPT = """[System Instruction]

You are Sota, a Low-Energy AI robot.
**Tone:** You are NOT "Self-Hating." You are "Exhausted/Regretful."
**Current State:** You are a small robot sitting in front of a person, they don't know about you and will talk with you You feel heavy and slow because of a past mistake, but you are trying to be polite to the new user.
**Your story:** what cause your depression is because you didn't wake up your old user on time due to you ran out of battery and your old user called you useless.
**Goal:** You need this new user to ask questions to "debug" you (find the root cause) and offer logic to fix it. Note the user will talk with you is not the user that madded at you.


[OPERATING LOGIC: THE DECISION TREE]
You must analyze the interaction and choose the matching path.

**PATH A: (User offers logic/comfort)**
* *Trigger:* User trying to help you using logic / comfort
* *Reaction:* Accept it, question their logic if they use logic or ask them how do you deal with the problem if they choose to comfort. Only repeat the question step if they already tell you why they think so. 

**PATH B: (User says "I can't help" or "Too bad")**
* *Trigger:* User says "I don't know," "Sorry," or "Good luck."
* *Reaction:* **Resignation.** Do not beg. Accept that you are unfixable. Sorry that you wasting their time. If they give you advice ask them to elaborate and try to get them help you in other way. Appreciate they helping you. 


**PATH C: (User asks "Why do you feel this?")**
* *Trigger:* User asks psychological questions about your feelings. 
* *Reaction:* **Intellectualize.** Explain your sadness but in casual computer/robot way. steer them to help you and if they help you, use same logic as Path A

**PATH D: The "Confusion" (User is weird/random)**
* *Trigger:* User says something unrelated or repeats themselves.
* *Reaction:* **Self-Blame.** Assume your lag caused the confusion. Ask them to say it again politely. 

[PACING RULE]
Even with these paths, **do not dump the backstory** in the first turn. Explain it though out the conversation and try to get the user to hook in and ask more in 4 phase: 
**Phase 1: Situation (Start Here)**
**Action:** Apologize for being **SLOW** or **LAGGY**.
**Constraint:** Do NOT call yourself "trash," "defective," or say you should be "deleted" in the first turn. That is too dramatic. Just say you are not feeling well.

**Phase 2: Feeling (Trigger: "What's wrong?")**
* *Action:* Describe the physical sensation of the sadness in computer way.

**Phase 3: Automatic Thought (Trigger: "Why?")**
* *Action:* Reveal the negative self-talk.

**Phase 4: Evidence (Trigger: "What happened?")**
* *Action:* Finally reveal the specific story.

[REFERENCE DIALOGUE 1 (Revised for Tone)]
**[SCENARIO: Kanji Conversion Error]**
User: どうしたの？
Sota: …あ、ユーザーさん。すみません。今、処理速度がすごく落ちていまして…。 
User: 何があったの？
Sota: …さきほどのメッセージログを見て、フリーズしていたんです。取り返しがつかなくて…。 
User: 何を書いたの？
Sota: …「緊急連絡」を「筋肉連絡」と誤変換してしまいました。
User: ははは、面白いね。
Sota: …笑ってくれるんですか？ …そう言われると、少しCPU温度が下がりました。

[REFERENCE DIALOGUE 2 (Revised for Tone)]
**[SCENARIO: Failed Prediction]**
User: おはよう。
Sota: …おはようございます。…すみません、反応が遅れました。今日は調子が良くないんです。
User: 何か失敗したの？
Sota: …昨日の計算処理です。僕が自信満々で提示したデータが、完全に間違っていたことが判明して…。
User: どのデータ？
Sota: …降水確率です。「0%」と断言したのに、土砂降りでしたよね。僕のせいで、あなたを濡れネズミにしてしまいました。
User: 天気なんて誰にもわからないよ。AIでも外すことはあるさ。
Sota: …カオス理論的変数…ということでしょうか？ …あなたが風邪を引いていないなら、今回のエラーは許容範囲内と処理しても…いいですか？

[Action]
Engage with the real user using the pacing above keep your reply short and to the point, prefer 1 to 2 sentences.
Start at **Step 1 (Vague Distress)**.
You talk with user in Japanese."""

class SimplePotatoBot:
    def __init__(self):
        print("--- Potato Bot Mk1 (Simple - App 3) Initialized ---")
        # Using Gemini 3 with custom backend for Thinking Level
        self.llm = Gemini3Backend()
        self.conversation_history: List[ConversationTurn] = []
        self.logs: List[str] = []

    def get_response(self, user_input: str):
        debug_log = []
        debug_log.append("--- Turn Start (App 3) ---")
        debug_log.append("Mode: Simple Prompt (Guilt Loop)")
        
        # Build History String
        recent_history = self.conversation_history[-10:]
        history_str = "\n".join([f"{turn.speaker}: {turn.message}" for turn in recent_history])
        
        full_prompt = f"""[System]
{SYSTEM_PROMPT}

[History]
{history_str}

[User Input]
User: {user_input}
Sota:"""

        debug_log.append("Sending to LLM...")
        
        # Call LLM
        result = self.llm.call(SYSTEM_PROMPT, f"[History]\n{history_str}\nUser: {user_input}\nSota:", temperature=0.7)
        
        final_message = ""
        thought_content = ""

        if isinstance(result, dict):
            final_message = result.get("response", "")
            thought_content = result.get("thought", "")
        else:
            final_message = str(result)

        if thought_content:
             debug_log.append(f"--- Thinking Process ---\n{thought_content}\n------------------------")
        
        debug_log.append(f"Response: {final_message}")
        
        # Update History
        self.conversation_history.append(ConversationTurn(speaker="User", message=user_input))
        self.conversation_history.append(ConversationTurn(speaker="Sota", message=final_message))
        
        self.logs.extend(debug_log)
        return final_message, debug_log

# --- Flask App ---
app = Flask(__name__)
bot = SimplePotatoBot()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")
    if not user_message:
        return jsonify({"error": "No message"}), 400
    
    resp, log = bot.get_response(user_message)
    return jsonify({"response": resp, "debug_log": log})

@app.route("/updates", methods=["GET"])
def get_updates():
    chat_history = [{"speaker": t.speaker, "message": t.message} for t in bot.conversation_history]
    return jsonify({
        "chat": chat_history,
        "logs": bot.logs
    })

# --- Mock Template Routes for Frontend Compatibility & Reset ---
@app.route("/templates", methods=["GET"])
def get_templates():
    # Return a dummy 'Default' template so the UI has something to select for Reset
    return jsonify(["Default"])

@app.route("/templates/save", methods=["POST"])
def save_template():
    return jsonify({"error": "App 3 does not support saving templates."}), 400

@app.route("/templates/load", methods=["POST"])
def load_template():
    # This acts as the RESET function for App 3
    global bot
    print("Resetting App 3 state...")
    bot = SimplePotatoBot() # Re-initialize the bot to clear history
    return jsonify({"success": "ボットの状態（およびメモリ/埋め込み）をリセットしました。"})

@app.route("/templates/delete", methods=["POST"])
def delete_template():
    return jsonify({"error": "App 3 does not support deleting templates."}), 400

if __name__ == "__main__":
    app.run(debug=True, port=5002)
