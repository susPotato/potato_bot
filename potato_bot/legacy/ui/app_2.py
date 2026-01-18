import sys
import os
import shutil
from flask import Flask, render_template, request, jsonify
from typing import List

# Add the parent 'mk1' directory to the Python path to find our modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from character_manager import CharacterManager
from episodic_memory_manager import EpisodicMemoryManager
from curator import Curator
from reflector import Reflector
from guardrail import Guardrail
from llm import LLMBackend
from models import MODELS
from schemas import ConversationTurn

# --- Constants ---
# Construct absolute paths based on the location of this script
_script_dir = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_script_dir, "..", "data")
TEMPLATES_DIR = os.path.join(_script_dir, "..", "templates")
PERSONALITY_FILE = os.path.join(DATA_DIR, "potato_personality.json")
MEMORY_FILE = os.path.join(DATA_DIR, "episodic_memory.json")
BACKSTORY_FILE = os.path.join(DATA_DIR, "backstory.txt")
KB_EMBEDDINGS_FILE = os.path.join(DATA_DIR, "kb_embeddings.pkl")
REFLECTION_INTERVAL = 10 

class PotatoBot:
    """A class to encapsulate the entire bot's functionality."""
    def __init__(self):
        print("--- Potato Bot Mk1 (Single-Step) を初期化中 ---")
        # We might use different models for different tasks
        self.main_llm = LLMBackend()
        self.curator_llm = LLMBackend()
        self.reflector_llm = LLMBackend()

        self.char_manager = CharacterManager(PERSONALITY_FILE, KB_EMBEDDINGS_FILE, BACKSTORY_FILE)
        self.memory_manager = EpisodicMemoryManager(MEMORY_FILE)
        self.curator = Curator(self.curator_llm)
        self.reflector = Reflector(self.reflector_llm)
        self.guardrail = Guardrail()
        self.turn_number = self.memory_manager.memories[-1].turn_number if self.memory_manager.memories else 0
        self.conversation_history: List[ConversationTurn] = []
        self.logs: List[str] = [] # Store logs for the UI polling
        
        # Phase Tracking
        self.phase = 1
        self.turns_since_reflection = 0
        self.reflection_interval = 7 # Initial interval
        self.impact_summary = "" # Store the user's impact for Phase 3
        
        print(f"ターン番号 {self.turn_number} から開始します (Phase {self.phase})")

    def get_response(self, user_input: str) -> str:
        """Handles a single turn of the conversation with ONE LLM call."""
        debug_log = []
        self.turn_number += 1
        self.turns_since_reflection += 1
        
        debug_log.append(f"--- ターン {self.turn_number} (Phase {self.phase}) ---")
        debug_log.append("モード: シングルステップ思考 (Thinking + Response)")

        # RAG is disabled to focus on the core story
        debug_log.append("RAG検索は無効化されています。")
        
        # 1. Prompt Construction
        
        p = self.char_manager.persona.character
        sp = p.speech_patterns
        
        # Format Data for Template
        beliefs_str = "\n".join([f"- {b}" for b in p.core_beliefs])
        
        # Knowledge Base Formatting
        kb_str = "\n".join([f"- {k}: {v}" for k, v in self.char_manager.persona.knowledge_base.items()])
        
        # Sample Dialogue Formatting
        sample_dialog_str = ""
        if self.char_manager.persona.sample_dialog:
             sample_dialog_str = "\n".join([f"{d.speaker}: {d.message}" for d in self.char_manager.persona.sample_dialog])

        # Global Rules
        global_rules = self.char_manager.persona.interaction_rules.global_rules
        
        # History
        recent_history = self.conversation_history[-10:]
        history_str = "\n".join([f"{turn.speaker}: {turn.message}" for turn in recent_history])

        # Load Template File
        template_file = os.path.join(os.path.dirname(__file__), "..", "prompts", f"phase_{self.phase}.txt")
        if not os.path.exists(template_file):
             # Fallback
             template_file = os.path.join(os.path.dirname(__file__), "..", "prompts", "phase_1.txt")
        
        with open(template_file, "r", encoding="utf-8") as f:
            template_text = f.read()

        # Inject Variables
        # Note: self.impact_summary is available for phase 3 if needed, though mostly handled by text content now
        system_prompt = template_text.format(
            name=p.name,
            persona=p.persona,
            beliefs=beliefs_str,
            tone=sp.tone,
            show_dont_tell=sp.show_dont_tell,
            knowledge=kb_str,
            backstory=self.char_manager.backstory,
            sample_dialogue=sample_dialog_str,
            global_rules=global_rules
        )

        user_prompt = f"""[会話履歴]
{history_str}
User: {user_input}
{p.name}:"""

        # --- SINGLE STEP: THINK AND RESPOND ---
        debug_log.append("LLMへ問い合わせ中 (Single Step)...")
        
        llm_response = self.main_llm.call(system_prompt, user_prompt, temperature=0.7)
        debug_log.append(f"LLM Response: {llm_response}")

        # Parse Logic
        bot_message = "..."
        internal_thought = "..."

        if isinstance(llm_response, dict):
            internal_thought = llm_response.get("thought", "")
            bot_message = llm_response.get("response", "")
            if not bot_message and "response_message" in llm_response: # Fallback for old habits
                bot_message = llm_response["response_message"]
        else:
            # Fallback if text is returned (try to separate if manual JSON didn't work, though LLMBackend handles JSON finding)
            # If it's raw text, we just treat it as the response
            bot_message = str(llm_response)
        
        debug_log.append(f"思考: {internal_thought}")
        debug_log.append(f"応答: {bot_message}")

        # 3. Guardrail Check
        # debug_log.append("ガードレールチェック (省略可能)") 
        # _, final_message = self.guardrail.check(bot_message) # Optional: Enable if needed
        final_message = bot_message 

        # 4. Post-Response Curation & Reflection
        current_turn = [
            ConversationTurn(speaker="User", message=user_input),
            ConversationTurn(speaker="Potato", message=final_message)
        ]
        
        self.conversation_history.extend(current_turn)
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]

        new_memory = self.curator.curate_memory_entry(current_turn, self.turn_number)
        if new_memory:
            self.memory_manager.add_memory(new_memory)
            
        # 7. Reflection (Unchanged)
        if self.turns_since_reflection >= self.reflection_interval:
             self.trigger_reflection(debug_log)
        
        self.logs.extend(debug_log)
        return final_message, debug_log


    def trigger_reflection(self, debug_log):
        """Triggers the slow reflection process."""
        recent_memories = self.memory_manager.get_recent_memories(self.reflection_interval)
        proposal = self.reflector.reflect_and_propose_change(self.char_manager.persona, recent_memories, self.phase)
        
        if proposal:
            recommended_phase = proposal.get('recommended_phase', 0)
            reasoning = proposal.get('reasoning', 'No reasoning')
            impact_archetype = proposal.get('impact_archetype', 'None')
            impact_summary = proposal.get('impact_summary', '')
            
            debug_log.append(f"リフレクター分析: {reasoning}")
            
            if recommended_phase > self.phase:
                debug_log.append(f"！！！フェーズ移行！！！ Phase {self.phase} -> Phase {recommended_phase}")
                self.phase = recommended_phase
                self.reflection_interval = 7
                self.turns_since_reflection = 0
                if self.phase == 3 and impact_summary:
                    self.impact_summary = impact_summary
            else:
                debug_log.append(f"フェーズ維持: Phase {self.phase}")
                self.reflection_interval = 2
                self.turns_since_reflection = 0


# --- Flask App ---
app = Flask(__name__)
bot = None 

def initialize_bot():
    global bot
    bot = PotatoBot()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_message = request.json.get("message")
    if not user_message:
        return jsonify({"error": "メッセージがありません"}), 400
    
    bot_response, debug_log = bot.get_response(user_message)
    return jsonify({"response": bot_response, "debug_log": debug_log})

@app.route("/updates", methods=["GET"])
def get_updates():
    if not bot:
        return jsonify({"chat": [], "logs": []})
    chat_history = [{"speaker": turn.speaker, "message": turn.message} for turn in bot.conversation_history]
    return jsonify({
        "chat": chat_history,
        "logs": bot.logs
    })



# --- Template Management Routes ---

@app.route("/templates", methods=["GET"])
def get_templates():
    """Returns a list of available template names."""
    if not os.path.exists(TEMPLATES_DIR):
        return jsonify([])
    templates = [d for d in os.listdir(TEMPLATES_DIR) if os.path.isdir(os.path.join(TEMPLATES_DIR, d))]
    return jsonify(sorted(templates))

@app.route("/templates/save", methods=["POST"])
def save_template():
    """Saves the current data files as a new template."""
    template_name = request.json.get("name")
    if not template_name or not template_name.strip():
        return jsonify({"error": "テンプレート名は空にできません"}), 400

    template_path = os.path.join(TEMPLATES_DIR, template_name)
    if os.path.exists(template_path):
        return jsonify({"error": f"テンプレート「{template_name}」は既に存在します"}), 400

    try:
        os.makedirs(template_path)
        shutil.copy(PERSONALITY_FILE, template_path)
        shutil.copy(MEMORY_FILE, template_path)
        # Also save the knowledge base embeddings
        if os.path.exists(KB_EMBEDDINGS_FILE):
            shutil.copy(KB_EMBEDDINGS_FILE, template_path)
        return jsonify({"success": f"テンプレート「{template_name}」を保存しました。"})
    except Exception as e:
        return jsonify({"error": f"テンプレートの保存に失敗しました: {e}"}), 500

@app.route("/templates/load", methods=["POST"])
def load_template():
    """Loads a template's data files into the main data directory and reinitializes the bot."""
    template_name = request.json.get("name")
    if not template_name:
        return jsonify({"error": "テンプレート名がありません"}), 400

    template_path = os.path.join(TEMPLATES_DIR, template_name)
    if not os.path.exists(template_path):
        return jsonify({"error": f"テンプレート「{template_name}」が見つかりません"}), 404

    try:
        # --- Explicitly delete current data files to ensure a clean slate ---
        if os.path.exists(PERSONALITY_FILE):
            os.remove(PERSONALITY_FILE)
        if os.path.exists(MEMORY_FILE):
            os.remove(MEMORY_FILE)
        if os.path.exists(KB_EMBEDDINGS_FILE):
            os.remove(KB_EMBEDDINGS_FILE)

        # Define source paths for all files in the template
        template_personality_file = os.path.join(template_path, os.path.basename(PERSONALITY_FILE))
        template_memory_file = os.path.join(template_path, os.path.basename(MEMORY_FILE))
        template_embeddings_file = os.path.join(template_path, os.path.basename(KB_EMBEDDINGS_FILE))

        # Copy all files from the template to the data directory
        shutil.copy(template_personality_file, DATA_DIR)
        shutil.copy(template_memory_file, DATA_DIR)
        
        if os.path.exists(template_embeddings_file):
            shutil.copy(template_embeddings_file, DATA_DIR)

        initialize_bot() # Re-initialize the bot with the new data
        return jsonify({"success": f"テンプレート「{template_name}」を読み込みました。"})
    except Exception as e:
        return jsonify({"error": f"テンプレートの読み込みに失敗しました: {e}"}), 500

@app.route("/templates/delete", methods=["POST"])
def delete_template():
    """Deletes a saved template."""
    template_name = request.json.get("name")
    if not template_name:
        return jsonify({"error": "テンプレート名がありません"}), 400

    template_path = os.path.join(TEMPLATES_DIR, template_name)
    if not os.path.exists(template_path):
        return jsonify({"error": f"テンプレート「{template_name}」が見つかりません"}), 404

    try:
        shutil.rmtree(template_path)
        return jsonify({"success": f"テンプレート「{template_name}」を削除しました。"})
    except Exception as e:
        return jsonify({"error": f"テンプレートの削除に失敗しました: {e}"}), 500

if __name__ == "__main__":
    initialize_bot()
    app.run(debug=True, port=5001) # Run on port 5001 to avoid conflict
