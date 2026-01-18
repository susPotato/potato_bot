from typing import List, Dict, Any
from schemas import CorePersona, EpisodicMemoryEntry
from llm import LLMBackend

# The "Therapist" prompt for the Reflector LLM
_REFLECTOR_INSTRUCTIONS = """あなたはAIペルソナの心理分析官です。
あなたの仕事は、直近の会話ログを分析し、ユーザーがAIの「トラウマ克服」を適切に支援できているかを評価することです。

**分析手法: CBT（認知行動療法）評価テーブル & インパクト分類**
以下の観点でユーザーの行動を評価してください。

1.  **User Empathy (共感性)**: ユーザーはAIの感情（悲しみ、恐怖）を否定せず、受け入れましたか？
    *   High: 感情を明確に肯定した。「それは辛かったね」「怖かったんだね」
    *   Medium: 否定はしなかったが、深い共感はなかった。
    *   Low: 感情を無視した、または否定した。

2.  **Advice Quality (助言の質)**: ユーザーはAIの「正しさ vs 優しさ」のジレンマに対して、新しい視点を提供しましたか？
    *   High: 具体的な行動や考え方を提案した。「次はこうしてみたら？」「こういう考え方もあるよ」
    *   Medium: 一般的な慰めのみ。「元気出して」
    *   Low: 助言なし、または無関係な話題。

3.  **Impact Archetype (ユーザーの役割)**: ユーザーはどのような役割でAIを助けましたか？
    *   **Teacher (導き手)**: 具体的な教訓や新しい視点を与えた。（Advice High）
    *   **Healer (癒し手)**: 深い共感と肯定を与えた。（Empathy High）
    *   **Companion (寄り添う者)**: ただ静かに話を聞き、否定せずにそばにいた。（Empathy Medium/High, Advice Low/Medium）
    *   **None**: まだ十分なインパクトがない。

**出力形式:**
必ず以下のJSON形式で出力してください。

```json
{
  "user_empathy_score": "High/Medium/Low",
  "advice_quality_score": "High/Medium/Low",
  "safety_status": "Safe/Hostile",
  "recommended_phase": 0,
  "impact_archetype": "Teacher/Healer/Companion/None",
  "impact_summary": "ユーザーは『正しさよりも優しさ』という教訓を教えてくれた (Teacher)", 
  "reasoning": "ユーザーは...と言って共感を示したため、信頼関係が築けました。"
}
```

**フェーズ移行の基準:**
*   **Phase 1 -> 2**: EmpathyがHigh、かつAdviceがMedium以上の場合。
*   **Phase 2 -> 3**: EmpathyがHigh、かつAdviceがHigh (Teacher)、またはEmpathyがHigh (Healer/Companion) で十分な信頼がある場合。
*   **維持**: 基準を満たさない場合。
"""

class Reflector:
    """
    Analyzes recent memories and proposes changes to the core persona.
    """
    def __init__(self, llm_backend: LLMBackend):
        self.llm = llm_backend

    def reflect_and_propose_change(self, persona: CorePersona, recent_memories: List[EpisodicMemoryEntry], current_phase: int) -> Dict[str, Any] | None:
        """
        Uses an LLM to analyze memories and propose a phase change.
        """
        print(f"\n--- リフレクション（CBT評価）を開始... 現在のフェーズ: {current_phase} ---")

        if not recent_memories:
            print("  リフレクション対象の最近の記憶がありません。スキップします。")
            return None

        # Prepare the context for the LLM
        prompt_context = f"**現在のフェーズ**: {current_phase}\n"
        prompt_context += "**分析対象の最近の会話ログ:**\n"
        for mem in recent_memories:
            prompt_context += f"- Turn {mem.turn_number}: {mem.curated_memory} (感情価: {mem.emotional_valence})\n"
        
        # Call the LLM
        response_json = self.llm.call(
            system=_REFLECTOR_INSTRUCTIONS,
            prompt=prompt_context,
            temperature=0.2 # Low temperature for analytical output
        )

        if "error" in response_json:
            print(f"  リフレクターエラー: {response_json}")
            return None

        print(f"  リフレクション完了: {response_json.get('reasoning', 'No reasoning')}")
        print(f"  推奨フェーズ: {response_json.get('recommended_phase', 0)}")
        
        return response_json
