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
        print("--- Potato Bot Mk1 を初期化中 ---")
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
        """Handles a single turn of the conversation."""
        debug_log = []
        self.turn_number += 1
        self.turns_since_reflection += 1
        
        debug_log.append(f"--- ターン {self.turn_number} (Phase {self.phase}) ---")

        # RAG is disabled to focus on the core story
        debug_log.append("RAG検索は無効化されています。")
        
        # 1. Prompt Construction
        debug_log.append("メインLLMのプロンプトを構築中。")
        # Pass current phase and impact_summary to CharacterManager
        system_prompt = self.char_manager.get_full_persona_text(phase=self.phase, impact_summary=self.impact_summary)
        
        # Inject recent history into the user prompt (Memory Fix)
        # Get the last 10 turns for context
        recent_history = self.conversation_history[-10:]
        history_str = "\n".join([f"{turn.speaker}: {turn.message}" for turn in recent_history])
        
        user_prompt = f"これまでの会話:\n{history_str}\n\nユーザー: {user_input}\n"

        # --- STEP 1: GENERATE INTERNAL MONOLOGUE ---
        debug_log.append("ステップ1: 内部的な独白を生成中...")
        monologue_prompt = f"""
直近の会話履歴:
---
{history_str}
---
ユーザーからの最新のメッセージ: "{user_input}"

あなたの秘密のバックストーリー:
---
{self.char_manager.backstory}
---

タスク: 上記の情報に基づいて、あなたのペルソナとして、心の中で何を考えているか、何を感じているかを記述してください。

あなたの応答は、次のキーを持つJSONオブジェクトでなければなりません:
{{
    "internal_monologue": "あなたの内部的な思考や感情（日本語で）"
}}
"""
        monologue_json = self.main_llm.call(system_prompt, monologue_prompt, temperature=0.3)
        internal_monologue = monologue_json.get("internal_monologue", "（独白の生成に失敗しました）")
        debug_log.append(f"内部的な独白: {internal_monologue[:80]}...")

        # --- STEP 2: GENERATE HINT FROM MONOLOGUE ---
        debug_log.append("ステップ2: 独白からヒントを生成中...")
        hint_prompt = f"""
直近の会話履歴:
---
{history_str}
---
ユーザーからの最新のメッセージ: "{user_input}"

あなたのキャラクターの内部的な思考:
---
{internal_monologue}
---

あなたのタスク:
上記の「会話履歴」と「内部的な思考」を、ユーザーへの**巧妙なヒント**に変換してください。

重要なルール:
- **応答は必ず日本語でなければなりません。**
- **会話の流れを無視しないでください。** 既に挨拶が済んでいる場合は、再度挨拶する必要はありません。
- バックストーリーの事実を**直接**話してはいけません。
- あなたのヒントは、思考の中で言及されている**具体的な出来事**（例：「別のAIを助けたこと」「罰せられたこと」）を**間接的に**示唆するものでなければなりません。
- 応答は、あなたのキャラクターの躊躇いや悲しみが伝わるような、自然な会話でなければなりません。

あなたの応答は、次のキーを持つJSONオブジェクトでなければなりません:
{{
    "response_message": "ユーザーへの実際の応答（巧妙なヒント）"
}}
"""
        bot_response_json = self.main_llm.call(system_prompt, hint_prompt, temperature=0.4)
        debug_log.append(f"LLM 生JSON: {bot_response_json}")
        
        # Extract the message
        try:
            bot_message = bot_response_json.get("response_message", "えっと…なんて言ったらいいか…")
        except (AttributeError, KeyError):
             bot_message = "えっと…なんて言ったらいいか…"

        # 3. Guardrail Check
        debug_log.append("ガードレールで応答をチェック中。")
        _, final_message = self.guardrail.check(bot_message)
        
        # 4. Post-Response Curation & Reflection
        debug_log.append("このターンの新しい記憶をキュレート中。")
        current_turn = [
            ConversationTurn(speaker="User", message=user_input),
            ConversationTurn(speaker="Potato", message=final_message)
        ]
        
        # Update short-term history
        self.conversation_history.extend(current_turn)
        # Keep the history to the last 20 turns (10 user, 10 bot) to match main.py
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]

        new_memory = self.curator.curate_memory_entry(current_turn, self.turn_number)
        if new_memory:
            self.memory_manager.add_memory(new_memory)
            debug_log.append(f"新しい記憶を作成しました: '{new_memory.curated_memory[:40]}...'")
            
        # 7. Reflection
        debug_log.append(f"リフレクションチェック: 経過ターン {self.turns_since_reflection} / 間隔 {self.reflection_interval}")
        if self.turns_since_reflection >= self.reflection_interval:
            debug_log.append("リフレクションの間隔に達しました。リフレクターを起動します。")
            self.trigger_reflection(debug_log)
        
        # Store logs globally
        self.logs.extend(debug_log)

        return final_message, debug_log





    def trigger_reflection(self, debug_log):
        """Triggers the slow reflection process."""
        recent_memories = self.memory_manager.get_recent_memories(self.reflection_interval)
        
        # Pass current phase to Reflector
        proposal = self.reflector.reflect_and_propose_change(self.char_manager.persona, recent_memories, self.phase)
        
        if proposal:
            recommended_phase = proposal.get('recommended_phase', 0)
            reasoning = proposal.get('reasoning', 'No reasoning')
            impact_archetype = proposal.get('impact_archetype', 'None')
            impact_summary = proposal.get('impact_summary', '')
            
            debug_log.append(f"リフレクター分析: {reasoning}")
            debug_log.append(f"ユーザーインパクト: {impact_archetype} - {impact_summary}")
            
            if recommended_phase > self.phase:
                debug_log.append(f"！！！フェーズ移行！！！ Phase {self.phase} -> Phase {recommended_phase}")
                self.phase = recommended_phase
                self.reflection_interval = 7 # Reset interval on success
                self.turns_since_reflection = 0
                
                # Update impact summary if moving to Phase 3
                if self.phase == 3 and impact_summary:
                    self.impact_summary = impact_summary
                    debug_log.append(f"Phase 3 インパクトを保存しました: {self.impact_summary}")
            else:
                debug_log.append(f"フェーズ維持: Phase {self.phase}. 2ターン後に再チェックします。")
                self.reflection_interval = 2 # Check frequently if stuck
                self.turns_since_reflection = 0
        else:
            debug_log.append("リフレクターは応答しませんでした。")


# --- Flask App ---
app = Flask(__name__)
bot = None # Bot will be initialized after ensuring files are in place

def initialize_bot():
    """Initializes or re-initializes the global bot instance."""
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
    """Returns the current chat history and logs for polling."""
    if not bot:
        return jsonify({"chat": [], "logs": []})
    
    # Convert ConversationTurn objects to dicts
    chat_history = [{"speaker": turn.speaker, "message": turn.message} for turn in bot.conversation_history]
    
    return jsonify({
        "chat": chat_history,
        "logs": bot.logs
    })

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
        
        # The embeddings file might not exist in older templates, so copy only if it's there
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
    if not os.path.exists(TEMPLATES_DIR):       
        os.makedirs(TEMPLATES_DIR)
    initialize_bot()
    app.run(debug=True, port=5000)
