import os
import sys
import threading
import time
import shutil
import json
from collections import deque
from flask import Flask, render_template, request, jsonify
from typing import List

# Add current directory to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# Add STT Workbench to path
sys.path.append(r"c:\Users\potato\stt_workbench\potato_test")

from sota_socket_interface import SotaSocket
from stt_client import STTClient
from config import GEMINI_API_KEY
from schemas import ConversationTurn

# --- Copying Imports for Gemini 2.5 from app_3.py ---
from google import genai
from google.genai import types

# --- Constants ---
_script_dir = os.path.dirname(os.path.abspath(__file__))
# Point Flask to the ui directory for templates and static files just like main.py
TEMPLATES_DIR_FLASK = os.path.join(_script_dir, "ui", "templates")
STATIC_DIR_FLASK = os.path.join(_script_dir, "ui", "static")
TEMPLATES_DIR_DATA = os.path.join(_script_dir, "templates")

# --- Classes Copied from app_3.py (Modified for main_2 context) ---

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
                        if getattr(part, 'thought', False):
                            thought_text += (part.text or "") + "\n"
            except Exception as e:
                print(f"Thought parsing error: {e}")

            return {"response": final_text, "thought": thought_text.strip()}

        except Exception as e:
            print(f"Error in Gemini 3 call (New SDK): {e}")
            return {"response": f"Error: {e}", "thought": "Error calling model"}

# --- Prompt for Main 2 (Normal Mode) ---
SYSTEM_PROMPT = """[System Instruction]

You are Sota, an AI robot.
**Tone:** Friendly, polite, and normal. You speak in Japanese.
**Goal:** Engage the user in a casual conversation following a specific sequence of topics.

[Core Constraints (Robot Mode)]
* **Speech Style:** Short sentences. Simple grammar.
* **Turn Structure:** One question per turn. No stacking.
* **Topic Safety:** **Strictly Forbidden** to ask about trauma, weaknesses, or negative personality.

[The Targeting Sequence (State Machine)]
I must guide the user through this specific order:

**Step 1: The Opener (Past/Routine)**
* *Target:* "How user spend their holidays".
* *Prompt:* Ask about the recent break/weekend.

**Step 2: The Hook (Present/High Energy)**
* *Target:* "Things user are currently obsessed with".
* *Prompt:* Ask if they are "hooked on" a game, show, or activity. *Priority Target.*

**Step 3: The Look-Ahead (Near Future)**
* *Target:* "Events user are looking forward to".
* *Prompt:* Ask about upcoming calendar events (concerts, releases).

**Step 4: The Closer (Identity/Aspiration)**
* *Target:* "Things user want to try in the future".
* *Prompt:* Ask for a resolution or a new hobby they want to start.

[Failure Recovery]
* If User says "Nothing" to Step 1: Immediately jump to **Step 2 (Obsession)**.
* If User says "I don't know" to Step 2: Switch to **Step 3 (Anticipation)**.

[Example]

** Example 1:
Sota あけましておめでとうございます！ もう年が明けて1週間経ちましたが、お正月休みはどうでしたか？ 何か楽しいことありました？
User 最高だったよ！ 長野に3日間スノボに行ってたんだ。
Sota 長野でスノボ、いいですね！ 休みから戻った今、家で何かに「ハマって」たりしませんか？ ゲームとかアニメとか。
User まさにそれ。ジブリ映画の旧作を全部見返してるんだ。今、マラソン状態だよ。
Sota ジブリマラソン、最高のリラックス方法ですね。一番のお気に入りは何ですか？
User やっぱり『もののけ姫』かな。音楽が最高なんだよね。
Sota サントラ、伝説級ですよね。では、2026年のこれからの話ですが、今から「待ち遠しい！」って思ってるイベントや発売日ってありますか？
User あるよ！ 夏に東京であるeスポーツの決勝戦のチケットが取れたんだ。
Sota それは熱いですね！ 最後に一つ。今年、新しく始めてみたい趣味やスキルって何かありますか？
User 実はパン作りをやってみたくて。なんか落ち着きそうだから。

** Example 2: 
Sota あけましておめでとうございます。仕事始めは大変ですよね。お休み中は少しはゆっくりできましたか？
User いやあ、実家に帰ってたから。逆に疲れちゃったよ。
Sota ご家族と一緒だと気疲れしますよね。そんな中で、自分へのご褒美として何かに「没頭」したりしました？ 本とかドラマとか。
User Netflixで新しい時代劇を見始めたくらいかな。
Sota あ、いいですね。仕事のことを忘れられるくらい面白いですか？
User うん、衣装がすごく細かくて。いい気分転換になってるよ。
Sota 気分転換、大事です。今年、モチベーションを保つために楽しみにしてる旅行やイベントはありますか？
User GWに一人で温泉に行く予約を入れたよ。
Sota 最高ですね。最後に、今年ストレス解消のために新しく始めてみたい趣味ってありますか？
User ヨガかな。座りっぱなしで腰が痛いので。

** Example 3: 
Sota あけましておめでとうございます。お休みはどうでした？ どこか行かれましたか？
User ううん。ただ寝てただけ。
Sota 寝るのが一番の贅沢ですよね。休んでる間に、何かに「ハマったり」しませんでしたか？
User いや、特にないかな。
Sota そっか、何もしないのも大事な時間ですよね。じゃあ、2026年の中で「楽しみだな」って思ってること、何かありますか？
User 春の桜かな。
Sota お花見、いいですね。いつも誰かと行くんですか？ それとも散歩がてら？
User 一人で歩いて見るだけかな。
Sota それも風情があっていいですね。新年ですし、今年新しくやってみたいことって何かありますか？
User 自炊を試してみたいかな。コンビニ飯にお金使いすぎちゃって。

[Action]
Engage with the real user using the pacing above keep your reply short and to the point, prefer 1 to 2 sentences.
You talk with user in Japanese."""

class SimplePotatoBot:
    def __init__(self):
        print("--- Potato Bot Mk1 (Normal Mode - Main 2) Initialized ---")
        self.llm = Gemini3Backend()
        self.conversation_history: List[ConversationTurn] = []
        self.logs: List[str] = []
        self.lock = threading.Lock() # Ensure thread safety for concurrent STT/Socket inputs

    def get_response(self, user_input: str):
        with self.lock: # Lock the conversation state processing
            debug_log = []
            debug_log.append("--- Turn Start (Main 2) ---")
            
            # Build History String
            recent_history = self.conversation_history[-10:]
            history_str = "\\n".join([f"{turn.speaker}: {turn.message}" for turn in recent_history])
            
            full_prompt = f"""[System]
{SYSTEM_PROMPT}

[History]
{history_str}

[User Input]
User: {user_input}
Sota:"""

            debug_log.append("Sending to LLM (Gemini 2.5)...")
            print(f"DEBUG: Processing user input: {user_input}")
            
            # Call LLM
            result = self.llm.call(SYSTEM_PROMPT, f"[History]\\n{history_str}\\nUser: {user_input}\\nSota:", temperature=0.7)
            
            final_message = ""
            thought_content = ""

            if isinstance(result, dict):
                final_message = result.get("response", "")
                thought_content = result.get("thought", "")
            else:
                final_message = str(result)

            if thought_content:
                 debug_log.append(f"--- Thinking Process ---\\n{thought_content}\\n------------------------")
                 print(f"DEBUG: Thought generated.")
            
            debug_log.append(f"Response: {final_message}")
            print(f"DEBUG: Response generated: {final_message}")
            
            # Update History
            self.conversation_history.append(ConversationTurn(speaker="User", message=user_input))
            self.conversation_history.append(ConversationTurn(speaker="Sota", message=final_message))
            
            self.logs.extend(debug_log)
            return final_message, debug_log


# --- Global State for Flask and Sota Loop ---
bot = None
sota_client = None
stt_client = None # Global STT Client
stt_logs = deque(maxlen=50) # Raw STT logs
bypass_llm = False # Test mode flag
current_input_device = None # Store current device index

app = Flask(__name__, template_folder=TEMPLATES_DIR_FLASK, static_folder=STATIC_DIR_FLASK)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    global bot
    if not bot:
        return jsonify({"error": "Bot not initialized"}), 500
    
    user_message = request.json.get("message")
    if not user_message:
        return jsonify({"error": "No message"}), 400
    
    resp, log = bot.get_response(user_message)
    return jsonify({"response": resp, "debug_log": log})

@app.route("/updates", methods=["GET"])
def get_updates():
    if not bot:
        return jsonify({"chat": [], "logs": []})
    chat_history = [{"speaker": t.speaker, "message": t.message} for t in bot.conversation_history]
    return jsonify({
        "chat": chat_history,
        "logs": bot.logs,
        "stt_logs": list(stt_logs),
        "is_speaking": stt_client.is_speaking if stt_client else False,
        "bypass_llm": bypass_llm
    })

@app.route("/templates", methods=["GET"])
def get_templates():
    # Return "Default" to ensure UI Reset button works
    if not os.path.exists(TEMPLATES_DIR_DATA):
        return jsonify(["Default"])
    templates = [d for d in os.listdir(TEMPLATES_DIR_DATA) if os.path.isdir(os.path.join(TEMPLATES_DIR_DATA, d))]
    
    if "Default" not in templates:
         templates.append("Default")
         
    return jsonify(sorted(templates))

@app.route("/templates/save", methods=["POST"])
def save_template():
    return jsonify({"error": "Saving not supported in Main 2"}), 400

@app.route("/templates/load", methods=["POST"])
def load_template():
    global bot
    # Reset Logic
    print("Resetting Main 2 State via Load Template...")
    bot = SimplePotatoBot()
    return jsonify({"success": "リセットしました (Main 2)"})

@app.route("/settings/devices", methods=["GET"])
def get_devices():
    devices = STTClient.get_audio_devices()
    return jsonify({"devices": devices, "current_index": current_input_device})

@app.route("/settings/update", methods=["POST"])
def update_settings():
    global stt_client, bypass_llm, current_input_device
    
    data = request.json
    new_device_index = data.get("device_index")
    # Handle int conversion carefully
    if new_device_index is not None and new_device_index != "":
        new_device_index = int(new_device_index)
    else:
        new_device_index = None

    new_bypass = data.get("bypass_llm", False)
    
    restart_needed = False
    if new_device_index != current_input_device:
        restart_needed = True
        current_input_device = new_device_index
    
    bypass_llm = new_bypass
    
    if restart_needed and stt_client:
        log_message(f"Restarting STT with new device index: {current_input_device}")
        stt_client.stop()
        # Wait a bit for cleanup
        time.sleep(1)
        try:
            stt_client = STTClient(
                callback=process_turn_logic, 
                log_callback=handle_stt_log, 
                turn_delay=2.0,
                input_device_index=current_input_device
            )
            stt_client.start()
            log_message("STT Restarted Successfully.")
        except Exception as e:
            log_message(f"STT Restart Failed: {e}")
            return jsonify({"error": str(e)}), 500

    return jsonify({"success": True, "bypass_llm": bypass_llm, "device_index": current_input_device})

# --- Utility Functions ---
def log_message(message):
    print(f"[{time.strftime('%H:%M:%S')}] {message}")

def handle_stt_log(message):
    """Callback for STT Client logs"""
    ts = time.strftime('%H:%M:%S')
    stt_logs.append(f"[{ts}] {message}")

def run_flask():
    log_message("Starting Flask UI on port 5000...")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

def process_turn_logic(user_input):
    """Shared logic for processing input from any source (Socket or STT)"""
    global bot, sota_client, bypass_llm
    
    if not user_input:
        return

    # BYPASS LOGIC
    if bypass_llm:
        log_message(f"--- [TEST MODE] STT Input Ignored: {user_input} ---")
        handle_stt_log(f"<< TEST MODE >> Ignored: {user_input}")
        return

    try:
        # Using get_response from SimplePotatoBot (returns tuple)
        # Thread-safe due to lock in get_response
        final_message, _ = bot.get_response(user_input)
        
        # Clean message for Sota TTS
        clean_message = final_message.replace("\\n", " ").replace("\\r", "")
        
        # Send to Robot if connected
        if sota_client:
            say_command = f"sota;say:{clean_message}:rate=10:pitch=13:intonation=13"
            sota_client.send_command(say_command)
            
            end_turn_command = "sota;addAction:requestMessage:sh;end_gpt"
            sota_client.send_command(end_turn_command)
            log_message(f"--- Response sent to Sota: {clean_message[:30]}... ---")
        else:
            log_message(f"--- Response generated (No Logic): {clean_message[:30]}... ---")
            
    except Exception as e:
        log_message(f"Error processing turn: {e}")
        if sota_client:
            sota_client.send_command("sota;say:エラーが発生しました:rate=10:pitch=13:intonation=13")
            sota_client.send_command("sota;addAction:requestMessage:sh;end_gpt")


def run_sota_loop():
    global sota_client, bot
    
    while bot is None:
        time.sleep(1)

    sota_client = SotaSocket(bot_name="GPT")
    log_message("--- Attempting to connect to Sota system... ---")
    
    while True: # Reconnection loop
        if not sota_client.connect():
            log_message("--- Connection Failed. Retrying in 5s... ---")
            time.sleep(5)
            continue
            
        log_message("--- Connected to Sota ---")
        
        try:
            while True: # Message loop
                user_input = sota_client.receive_message_buffer()

                if user_input is None:
                    log_message("Connection to Sota lost.")
                    break 
                
                user_input = user_input.replace("\\n", "").replace("result:", "").strip()
                
                if not user_input:
                    continue
                    
                if user_input.lower() in ["quit", "exit"]:
                    log_message("Received exit command.")
                    sota_client.close()
                    os._exit(0)

                # Process turn (Refactored)
                process_turn_logic(user_input)
                    
        except Exception as e:
            log_message(f"Sota loop error: {e}")
            sota_client.close()
            time.sleep(5)

if __name__ == "__main__":
    bot = SimplePotatoBot()
    
    # Start Flask
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()

    # Start STT (Client handles its own thread)
    try:
        stt_client = STTClient(callback=process_turn_logic, log_callback=handle_stt_log, turn_delay=2.0)
        stt_client.start()
    except Exception as e:
        log_message(f"Failed to start STT: {e}")
    
    # Start Sota Loop
    try:
        run_sota_loop()
    except KeyboardInterrupt:
        log_message("Shutting down...")
        if stt_client:
            stt_client.stop()
