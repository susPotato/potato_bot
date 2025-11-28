import os
import sys
import threading
import time
import shutil
import json
from collections import deque
from flask import Flask, render_template, request, jsonify

# Add current directory to sys.path to ensure imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from character_manager import CharacterManager
from episodic_memory_manager import EpisodicMemoryManager
from curator import Curator
from reflector import Reflector
from guardrail import Guardrail
from llm import LLMBackend
from models import MODELS
from schemas import ConversationTurn
from sota_socket_interface import SotaSocket

# --- Constants ---
_script_dir = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_script_dir, "data")
# Point Flask to the ui directory for templates and static files
TEMPLATES_DIR_FLASK = os.path.join(_script_dir, "ui", "templates")
STATIC_DIR_FLASK = os.path.join(_script_dir, "ui", "static")
# Directory for saving/loading data templates
TEMPLATES_DIR_DATA = os.path.join(_script_dir, "templates")

PERSONALITY_FILE = os.path.join(DATA_DIR, "potato_personality.json")
MEMORY_FILE = os.path.join(DATA_DIR, "episodic_memory.json")
BACKSTORY_FILE = os.path.join(DATA_DIR, "backstory.txt")
KB_EMBEDDINGS_FILE = os.path.join(DATA_DIR, "kb_embeddings.pkl")
REFLECTION_INTERVAL = 10

# Global State
conversation_log = deque(maxlen=100)
chat_history = deque(maxlen=50)
bot = None
sota_client = None

# Flask App
app = Flask(__name__, template_folder=TEMPLATES_DIR_FLASK, static_folder=STATIC_DIR_FLASK)

def log_message(message):
    timestamp = time.strftime("%H:%M:%S")
    entry = f"[{timestamp}] {message}"
    print(entry)
    conversation_log.append(entry)

def add_chat_entry(speaker, message):
    chat_history.append({"speaker": speaker, "message": message})

class PotatoBot:
    def __init__(self):
        log_message("--- Potato Bot Mk1 を初期化中 ---")
        
        # Initialize Backend Systems
        try:
            self.main_llm = LLMBackend()
            self.curator_llm = LLMBackend()
            self.reflector_llm = LLMBackend() # This might need a stronger model in the future

            # Fix: Provide all required arguments for CharacterManager
            self.char_manager = CharacterManager(PERSONALITY_FILE, KB_EMBEDDINGS_FILE, BACKSTORY_FILE)
            self.memory_manager = EpisodicMemoryManager(MEMORY_FILE)
            self.curator = Curator(self.curator_llm)
            self.reflector = Reflector(self.reflector_llm)
            self.guardrail = Guardrail()
            
            self.turn_number = 0
            if self.memory_manager.memories:
                 self.turn_number = self.memory_manager.memories[-1].turn_number
                 
            log_message(f"Bot Ready. Starting from turn {self.turn_number}")

        except Exception as e:
            log_message(f"Critical Error during initialization: {e}")
            raise e

    def process_turn(self, user_input: str) -> str:
        self.turn_number += 1
        log_message(f"--- ターン {self.turn_number} ---")
        log_message(f"ユーザー: {user_input}")
        add_chat_entry("User", user_input)

        # 1. Create a query embedding from the user's input
        query_embedding = MODELS.embedding_model.encode(user_input).tolist()

        # 2. Search for relevant memories (RAG)
        relevant_memories = self.memory_manager.search_memories(query_embedding, top_k=3)

        # 3. Construct the prompt for the main LLM
        system_prompt = self.char_manager.get_full_persona_text()
        
        user_prompt = "これが現在の会話です。\n"
        user_prompt += f"ユーザー: {user_input}\n"
        
        if relevant_memories:
            user_prompt += "\n過去の会話からの関連する記憶は次の通りです:\n"
            for mem in relevant_memories:
                user_prompt += f"- {mem.curated_memory}\n"
        
        user_prompt += f"\nさて、{self.char_manager.persona.character.name}として、あなたのJSON応答は何ですか？"

        # 4. Call the main LLM
        bot_response = self.main_llm.call(system_prompt, user_prompt)

        if isinstance(bot_response, dict):
             # It's a JSON object (e.g. guardrail or structured reply)
            if "error" in bot_response:
                bot_message = "ええと。。。なんて言ったらいいのかわからない。"
            else:
                bot_message = bot_response.get("response_message", "...")
        else:
            # It's a plain string (standard chat)
            bot_message = str(bot_response)

        # 5. Check the response against the guardrail
        is_safe, final_message = self.guardrail.check(bot_message)
        
        log_message(f"Potato: {final_message}")
        add_chat_entry("Potato", final_message)

        # 6. Curate a new memory from this turn
        current_turn = [
            ConversationTurn(speaker="User", message=user_input),
            ConversationTurn(speaker="Potato", message=final_message)
        ]
        new_memory_entry = self.curator.curate_memory_entry(current_turn, self.turn_number)
        if new_memory_entry:
            self.memory_manager.add_memory(new_memory_entry)

        # 7. Check if it's time to reflect
        if self.turn_number % REFLECTION_INTERVAL == 0:
            self._perform_reflection()

        return final_message

    def _perform_reflection(self):
        recent_memories = self.memory_manager.get_recent_memories(REFLECTION_INTERVAL)
        proposal = self.reflector.reflect_and_propose_change(self.char_manager.persona, recent_memories)
        
        if proposal:
            # Update the in-memory persona dictionary
            current_persona_dict = self.char_manager.persona.dict()
            belief_to_update = proposal['belief_to_update']
            new_belief = proposal['new_belief']

            # Find and replace the belief
            for i, belief in enumerate(current_persona_dict['character']['core_beliefs']):
                if belief == belief_to_update:
                    current_persona_dict['character']['core_beliefs'][i] = new_belief
                    break
            
            # Save the updated persona back to the file
            self.char_manager.update_and_save_persona(current_persona_dict)
            log_message(f"Reflection: Updated belief '{belief_to_update}' to '{new_belief}'")

# --- Flask Routes ---

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/updates")
def get_updates():
    """Returns the conversation log and chat history for polling."""
    return jsonify({
        "logs": list(conversation_log),
        "chat": list(chat_history)
    })

@app.route("/chat", methods=["POST"])
def chat():
    """Web chat endpoint (for testing or direct interaction)"""
    global bot
    if not bot:
        return jsonify({"error": "Bot not initialized"}), 500
        
    user_message = request.json.get("message")
    if not user_message:
        return jsonify({"error": "No message"}), 400
    
    response = bot.process_turn(user_message)
    return jsonify({"response": response, "debug_log": []})

# --- Template Management Routes (from ui/app.py) ---

@app.route("/templates", methods=["GET"])
def get_templates():
    if not os.path.exists(TEMPLATES_DIR_DATA):
        return jsonify([])
    templates = [d for d in os.listdir(TEMPLATES_DIR_DATA) if os.path.isdir(os.path.join(TEMPLATES_DIR_DATA, d))]
    return jsonify(sorted(templates))

@app.route("/templates/save", methods=["POST"])
def save_template():
    template_name = request.json.get("name")
    if not template_name or not template_name.strip():
        return jsonify({"error": "Template name cannot be empty"}), 400

    template_path = os.path.join(TEMPLATES_DIR_DATA, template_name)
    if os.path.exists(template_path):
        return jsonify({"error": f"Template '{template_name}' already exists"}), 400

    try:
        os.makedirs(template_path)
        shutil.copy(PERSONALITY_FILE, template_path)
        shutil.copy(MEMORY_FILE, template_path)
        if os.path.exists(KB_EMBEDDINGS_FILE):
            shutil.copy(KB_EMBEDDINGS_FILE, template_path)
        return jsonify({"success": f"Saved template '{template_name}'."})
    except Exception as e:
        return jsonify({"error": f"Failed to save template: {e}"}), 500

@app.route("/templates/load", methods=["POST"])
def load_template():
    template_name = request.json.get("name")
    if not template_name:
        return jsonify({"error": "Template name required"}), 400

    template_path = os.path.join(TEMPLATES_DIR_DATA, template_name)
    if not os.path.exists(template_path):
        return jsonify({"error": f"Template '{template_name}' not found"}), 404

    try:
        # Clear current data
        if os.path.exists(PERSONALITY_FILE): os.remove(PERSONALITY_FILE)
        if os.path.exists(MEMORY_FILE): os.remove(MEMORY_FILE)
        if os.path.exists(KB_EMBEDDINGS_FILE): os.remove(KB_EMBEDDINGS_FILE)

        # Copy from template
        shutil.copy(os.path.join(template_path, os.path.basename(PERSONALITY_FILE)), DATA_DIR)
        shutil.copy(os.path.join(template_path, os.path.basename(MEMORY_FILE)), DATA_DIR)
        
        emb_file = os.path.join(template_path, os.path.basename(KB_EMBEDDINGS_FILE))
        if os.path.exists(emb_file):
            shutil.copy(emb_file, DATA_DIR)

        # Re-initialize bot
        initialize_bot()
        return jsonify({"success": f"Loaded template '{template_name}'."})
    except Exception as e:
        return jsonify({"error": f"Failed to load template: {e}"}), 500

@app.route("/templates/delete", methods=["POST"])
def delete_template():
    template_name = request.json.get("name")
    if not template_name:
        return jsonify({"error": "Template name required"}), 400

    template_path = os.path.join(TEMPLATES_DIR_DATA, template_name)
    if not os.path.exists(template_path):
        return jsonify({"error": f"Template '{template_name}' not found"}), 404

    try:
        shutil.rmtree(template_path)
        return jsonify({"success": f"Deleted template '{template_name}'."})
    except Exception as e:
        return jsonify({"error": f"Failed to delete template: {e}"}), 500


def initialize_bot():
    global bot
    bot = PotatoBot()

def run_flask():
    log_message("Starting Flask UI on port 5000...")
    # Use threading=True for development server but we are already in a thread
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)

def run_sota_loop():
    global sota_client, bot
    
    # Wait for bot to be initialized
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
                    break # Break to reconnection loop

                # Clean up message
                user_input = user_input.replace("\n", "").replace("result:", "").strip()
                
                if not user_input:
                    continue
                    
                # Handle exit command
                if user_input.lower() in ["quit", "exit"]:
                    log_message("Recieved exit command.")
                    sota_client.close()
                    os._exit(0)

                # Process turn
                try:
                    final_message = bot.process_turn(user_input)
                    
                    # Send response
                    # Ensure no newlines in the message sent to Sota
                    clean_message = final_message.replace("\n", " ").replace("\r", "")
                    say_command = f"sota;say:{clean_message}:rate=10:pitch=13:intonation=13"
                    sota_client.send_command(say_command)
                    
                    end_turn_command = "sota;addAction:requestMessage:sh;end_gpt"
                    sota_client.send_command(end_turn_command)
                    log_message("--- Response sent to Sota ---")
                    
                except Exception as e:
                    log_message(f"Error processing turn: {e}")
                    # Send fallback response    
                    sota_client.send_command("sota;say:エラーが発生しました:rate=10:pitch=13:intonation=13")
                    sota_client.send_command("sota;addAction:requestMessage:sh;end_gpt")

        except Exception as e:
            log_message(f"Sota loop error: {e}")
            sota_client.close()
            time.sleep(5)

if __name__ == "__main__":
    # Initialize data directory if needed
    if not os.path.exists(TEMPLATES_DIR_DATA):
        os.makedirs(TEMPLATES_DIR_DATA)
        
    initialize_bot()

    # Start Flask in a separate thread
    flask_thread = threading.Thread(target=run_flask, daemon=True)
    flask_thread.start()
    
    # Run Sota loop in main thread
    try:
        run_sota_loop()
    except KeyboardInterrupt:
        log_message("Shutting down...")
