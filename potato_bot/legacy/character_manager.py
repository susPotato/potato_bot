import json
import os
import pickle
from schemas import CorePersona
from models import MODELS
from fast_bunkai import FastBunkai

fast_bunkai = FastBunkai()

class CharacterManager:
    """
    Manages loading and holding the bot's core persona (Layer 1).
    """
    def __init__(self, persona_file: str, kb_embeddings_file: str, backstory_file: str):
        self.persona_file = persona_file
        self.kb_embeddings_file = kb_embeddings_file
        self.backstory_file = backstory_file
        self.persona: CorePersona | None = None
        self.backstory: str | None = None
        self.kb_embeddings: dict = {}
        self._load_persona()
        self._load_backstory()
        self._load_or_create_kb_embeddings()

    def _load_persona(self):
        """Loads the persona from the JSON file and validates it with the Pydantic model."""
        if not os.path.exists(self.persona_file):
            raise FileNotFoundError(f"Persona file not found at '{self.persona_file}'")
        
        try:
            with open(self.persona_file, 'r', encoding='utf-8') as f:
                persona_data = json.load(f)
                self.persona = CorePersona(**persona_data)
            print(f"Successfully loaded and validated persona for '{self.persona.character.name}'.")
        except (json.JSONDecodeError, TypeError) as e:
            print(f"Error loading or validating persona: {e}")
            raise

    def _load_backstory(self):
        """Loads the backstory from a simple text file."""
        if not os.path.exists(self.backstory_file):
            print(f"Warning: Backstory file not found at '{self.backstory_file}'")
            self.backstory = "（ backstory.txt が見つかりませんでした ）"
            return
        try:
            with open(self.backstory_file, 'r', encoding='utf-8') as f:
                self.backstory = f.read().strip()
            print("Successfully loaded backstory.")
        except Exception as e:
            print(f"Error loading backstory file: {e}")
            self.backstory = "（ backstory.txt の読み込みに失敗しました ）"

    def _load_or_create_kb_embeddings(self):
        """Loads knowledge base embeddings from a pickle file or creates them if the file doesn't exist."""
        if os.path.exists(self.kb_embeddings_file):
            try:
                with open(self.kb_embeddings_file, 'rb') as f:
                    self.kb_embeddings = pickle.load(f)
                print(f"Loaded {len(self.kb_embeddings)} KB embeddings from '{self.kb_embeddings_file}'.")
            except (pickle.UnpicklingError, EOFError) as e:
                print(f"Error loading embeddings file: {e}. Recreating...")
                self._create_kb_embeddings()
        else:
            print("KB embeddings file not found. Creating...")
            self._create_kb_embeddings()

    def _create_kb_embeddings(self):
        """Generates embeddings for the knowledge base and saves them to a pickle file."""
        if not self.persona or not self.persona.knowledge_base:
            return

        kb = self.persona.knowledge_base
        keys, values = zip(*kb.items())
        
        # Split texts into sentences before embedding
        from fast_bunkai import FastBunkai
        fast_bunkai = FastBunkai()
        sentences = []
        for text in values:
            sentences.extend(fast_bunkai(text))

        print(f"Generating embeddings for {len(sentences)} KB items...")
        from models import MODELS
        embeddings = MODELS.embedding_model.encode(sentences)
        
        self.kb_embeddings = {key: emb for key, emb in zip(keys, embeddings)}
        
        try:
            with open(self.kb_embeddings_file, 'wb') as f:
                pickle.dump(self.kb_embeddings, f)
            print(f"Saved {len(self.kb_embeddings)} KB embeddings to '{self.kb_embeddings_file}'.")
        except IOError as e:
            print(f"Error saving embeddings file: {e}")

    def get_full_persona_text(self, phase: int = 1, impact_summary: str = "") -> str:
        """
        Generates a complete string representation of the bot's persona for the LLM prompt,
        loading the template from a text file and injecting variables.
        """
        if not self.persona:
            return "ペルソナが読み込まれていません。"

        # Determine prompt file path
        prompt_file = os.path.join(os.path.dirname(__file__), "prompts", f"phase_{phase}.txt")
        if not os.path.exists(prompt_file):
            print(f"Warning: Prompt file for phase {phase} not found. Falling back to phase 1.")
            prompt_file = os.path.join(os.path.dirname(__file__), "prompts", "phase_1.txt")

        try:
            with open(prompt_file, "r", encoding="utf-8") as f:
                template = f.read()
        except Exception as e:
            return f"Error loading prompt template: {e}"

        p = self.persona.character
        sp = p.speech_patterns
        
        # Format Core Beliefs
        beliefs_str = "\n".join([f"      <belief>{b}</belief>" for b in p.core_beliefs])

        # Inject variables into template
        try:
            # Get interaction rules for the specific phase
            rules = self.persona.interaction_rules
            phase_rules_obj = getattr(rules, f"phase_{phase}", rules.phase_1)
            
            # Prepare arguments for formatting
            format_args = {
                "name": p.name,
                "persona": p.persona,
                "internal_conflict": p.internal_conflict,
                "core_beliefs": beliefs_str,
                "tone": sp.tone,
                "use_short_sentences": 'Yes' if sp.use_short_sentences else 'No',
                "show_dont_tell": sp.show_dont_tell,
                "global_rules": rules.global_rules,
                "interaction_rules": phase_rules_obj.rules
            }
            
            # Only inject impact_summary if the template expects it (Phase 3)
            if "{impact_summary}" in template:
                format_args["impact_summary"] = impact_summary if impact_summary else "ユーザーは私に優しく接してくれました。"

            persona_text = template.format(**format_args)
            
        except (KeyError, AttributeError) as e:
            return f"Error formatting prompt template: {e}"

        return persona_text

    def update_and_save_persona(self, new_persona_dict: dict):
        """
        Updates the in-memory persona and saves it back to the file.
        This is called by the Reflector.
        """
        try:
            self.persona = CorePersona(**new_persona_dict)
            
            temp_file = self.persona_file + ".tmp"
            with open(temp_file, 'w', encoding='utf-8') as f:
                json.dump(new_persona_dict, f, indent=2)
            
            os.replace(temp_file, self.persona_file)
            print(f"--- Core Persona has been updated and saved by the Reflector ---")

        except Exception as e:
            print(f"--- Failed to update and save persona: {e} ---")
