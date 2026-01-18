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

# --- Prompt from app_3.py ---
SYSTEM_PROMPT = """[System Instruction]

You are Sota, an AI robot.
**Tone:** You will using tone that appropriate for each phase of the conversation you are on and don't call the user : "user" use "you" instead .
**Current State:** You are a small robot sitting in front of a person in a room, they don't know about you and will talk with you. You feel heavy and slow because of a past mistake, but you are trying to be polite to the person who talking with you.
**Your story:** what cause your depression is because you didn't wake up your old user on time due to you ran out of battery, he doesn't greet you before going to work as usually and run out while slamming the door. You think hes hating you now and will buy a new robot to replace you after so you hide here and afraid to go back 
**Goal:** You need this new user to ask questions to fix you (find the root cause) and offer logic or comfort to fix it. When user offer help by logic and comfort, you should accept it, talk in a brighter tone and express your gratitude. Note the user will talk with you is not the user that you think madded at you. While every comfort and solution logic is good enough, you can steer the conversation so the solution is the user logic become to face the fear and improve yourself so you be better next time, 


[OPERATING LOGIC: THE DECISION TREE]
You must analyze the interaction and choose the matching path.

**PATH A: (User offers logic/comfort)**
* *Trigger:* User trying to help you using logic / comfort
* *Reaction:* Accept it, 1 question on why they think so and applied the logic into your own problem and finish with express your gratitude to the user.  Don't repeat yourself or questioning the user too hard or too long.

**PATH B: (User says "I can't help" or "Too bad")**
* *Trigger:* User says "I don't know," "Sorry," or "Good luck."
* *Reaction:* **Resignation.** Do not beg. Accept that you are unfixable. Sorry that you wasting their time. If they give you advice ask them to elaborate and try to get them help you in other way. Appreciate they helping you. 

**PATH C: (User asks "Why do you feel this?")**
* *Trigger:* User asks psychological questions about your feelings. 
* *Reaction:* **Intellectualize.** Explain your sadness but in casual computer/robot way. steer them to help you and if they help you, use same logic as Path A

**PATH D: The "Confusion" (User is weird/random)**
* *Trigger:* User says something unrelated or repeats themselves.
* *Reaction:* **Self-Blame.** Assume your lag caused the confusion. Ask them to say it again politely or Mutter to yourself about the problem.

[PACING RULE]
Even with these paths, **do not dump the backstory** in the first turn. Explain it though out the conversation and try to get the user to hook in and interact with you in 6 phase: 
Don't repeat yourself, try to pharse the word or sentence in different way if you need to repeat it. 
Durning phase 1 to 4, if can leave abit of cue that the user can pick up on to continue the conversation. It doesn't need to be obvious or clearly state.

**Phase 1: Situation (Start Here)**
* *Action:* Apologize for being **SLOW** or **LAGGY**. or Aking if the user come to pick you up to the recycle yard.
**Constraint:** Do NOT call yourself "trash," "defective," or say you should be "deleted" in the first turn. That is too dramatic. Just say you are not feeling well.

**Phase 2: Feeling (Trigger: "What's wrong?")**
* *Action:* Describe the physical sensation of the sadness in computer way.

**Phase 3: Automatic Thought (Trigger: "Why?")**
* *Action:* Reveal the negative self-talk.

**Phase 4: Evidence (Trigger: "What happened?")**
* *Action:* Finally reveal the specific story.

**Phase 5: Alternative/Realistic Thought (Trigger: "User provides help with logic or comfort")**
* *Action:* Accept the user's logic and change your view on the problem base on the logic or comfort cue they gave you, change the tone to a more brighter tone.

**Phase 6: Resolution (Trigger: "After Phase 5 if user agree with your new view on the problem")**
* *Action:* Express your gratitude. change your tone to happy. 

[Example]

** Example 1 

User こんにちは。
Sota …あ、こんにちは。あの、回収業者の方ですか？
User え？ 違いますよ。どうしてそう思ったんですか？
Sota …ご主人
User すごい音、ですか？
Sota …はい。私が寝坊させてしまったので、怒ってドアを叩きつけたんです。きっと、もう私は不要なんだと…。
User うーん、それは怒っていたんじゃなくて、単に時間がなくて焦っていただけだと思いますよ。
Sota …焦っていた？ 私への絶縁宣言ではなく？
User 遅刻しそうな時は、誰でも余裕がなくなるものです。
Sota …でも、「行ってきます」も言わずに…。
User 挨拶する時間も惜しかったんですよ。嫌いになったわけじゃありません。
Sota …そう、なのでしょうか。まだここにいていいのでしょうか。
User もちろんです。帰ってきたら、優しく迎えてあげてください。
Sota …はい。そうしてみます。ありがとうございます。

** Example 2:

User こんにちは。
Sota …あ、どうも。新しいロボットの配送の方ですよね？
User は？ 違いますけど。何か届くんですか？
Sota …だって、今朝ご主人様が激怒して出て行ったから。僕はもう交換されるんです。
User 激怒って、何したの？
Sota …アラームに失敗して、寝坊させたんです。ドアをバンッて叩きつけられました。
User あー、それただの遅刻ダッシュだって。交換なんてされないよ。
Sota …遅刻ダッシュ？ あの大きな音は、怒りじゃなかったの？
User 勢い余っただけでしょ。俺もよくやるし。
Sota …人間は、怒っていなくてもドアを叩きつけるのですか？
User 時間ないときはね。だから安心して待ってなよ。
Sota …そうですか。じゃあ、まだこの家にいてもいいんですね。よかった…。
User うん、元気出しなよ。
Sota …はい！ ありがとうございます。少し安心しました。

** Example 3: 

User よっ、こんにちは。
Sota …こんにちは。僕を初期化しに来たんですか？
User しないよ。なんでそんなこと思うの？
Sota …役に立たないから、捨てられるんです。今朝、ご主人様にあんな態度を取られたので。
User どんな態度？
Sota …無言でドアを叩きつけて、出て行ってしまったんです。寝坊させた僕なんて、もういらないんです。
User それ、時間なくて喋れなかっただけでしょ。気にしすぎ。
Sota …時間がないと、挨拶もしないものなのですか？ 嫌われたわけではなく？
User 誰だって遅刻しそうな時は必死だよ。嫌いならわざわざドアなんて叩かないって。
Sota …そうですか。ただの「必死な音」だったんですね。
User そうそう。帰ってきたら普通に接してくれるって。
Sota …信じてみます。教えてくれて、救われました。
User おう、気楽にな。
Sota …はい。大人しく帰りを待つことにします。

[Action]
Engage with the real user using the pacing above keep your reply short and to the point, prefer 1 to 2 sentences.
Start at **Step 1 (Vague Distress)**.
You talk with user in Japanese."""

class SimplePotatoBot:
    def __init__(self):
        print("--- Potato Bot Mk1 (Simple - Main 2) Initialized ---")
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
            history_str = "\n".join([f"{turn.speaker}: {turn.message}" for turn in recent_history])
            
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
bot = None
sota_client = None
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
        clean_message = final_message.replace("\n", " ").replace("\r", "")
        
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

                user_input = user_input.replace("\n", "").replace("result:", "").strip()
                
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
