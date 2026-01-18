# Potato Bot Mk1 System Details

## 1. System Overview
**Potato Bot Mk1** acts as the brain for "Sota," a small robot companion. The system is designed to be **multimodal** (Speech-to-Text $\rightarrow$ LLM $\rightarrow$ Robot Action) and operates in two distinct personality modes depending on the entry point (`main.py` or `main_2.py`).

## 2. System Architecture Diagram

```mermaid
graph TD
    User((User)) -->|Audio| Mic[Microphone]
    Mic -->|Raw Audio| STT[STTClient\n(PotatoRecorder)]
    STT -->|Voice Activity Detection| VAD{Speaking?}
    VAD -- Yes --> Buffer[Buffer Audio]
    VAD -- No (Silence > 2s) --> Transcribe[Transcribe Text]
    
    Transcribe -->|User Input Text| Main[Main Controller\n(SimplePotatoBot)]
    
    subgraph "Reasoning Core"
        Main -->|Prompt + History| LLM[Gemini 2.5 Flash]
        LLM -->|Response + Thought| Main
    end
    
    Main -->|Cleaned Response| Socket[SotaSocket\n(TCP Client)]
    
    subgraph "Robot Hardware"
        Socket -->|TCP: sota;say...| Robot[Sota Robot]
        Robot -->|TTS Audio| User
        Robot -->|Motion| User
    end
    
    subgraph "User Interface"
        Main -.->|Update Logs| Flask[Flask Web Server]
        Flask -.->|Visuals| Browser[Web Browser]
    end
```

## 3. Operational Modes
The bot runs on **Gemini 2.5 Flash** but switches behavior based on the script used.

### **Mode A: Story/Depressed Mode** (`main.py`)
*   **Persona:** A depressed robot who believes it is being discarded because it overscpt and caused its owner to "slam the door" (a misunderstanding).
*   **Goal:** Guide the user to "fix" the robot by offering logic and comfort.
*   **Conversation Phases:**
    1.  **Vague Distress:** Apologizing for being slow.
    2.  **Disclosure:** Admitting sadness/fear of disposal.
    3.  **Core Conflict:** Revealing the "door slamming" incident.
    4.  **Resolution:** Accepting the user's explanation (it was just a rush, not anger) and recovering.

### **Mode B: Normal/New Year Mode** (`main_2.py`)
*   **Persona:** A cheerful, polite robot making casual conversation.
*   **Goal:** Guide the user through a **4-Step Targeting Sequence** to engage in "small talk."
*   **Conversation Logic (State Machine):**
    *   **Step 1 (Opener):** *Target:* **Holidays/New Year**. "How did you spend your break?"
    *   **Step 2 (Hook):** *Target:* **Current Obsessions**. "Are you hooked on anything right now? (Games, Shows)"
    *   **Step 3 (Look-Ahead):** *Target:* **Future Events**. "Any upcoming concerts or releases you are waiting for?"
    *   **Step 4 (Identity):** *Target:* **Aspirations**. "Anything new you want to start this year?"
*   **Failure Recovery:** If the user says "Nothing" or "I don't know," the bot automatically skips to the next step in the sequence logic.

## 3. Robot Interface (TCP Protocol)
The system communicates with the physical robot (Sota) via a **TCP Socket** connection (`sota_socket_interface.py`).

### **Connection Details**
*   **Protocol:** TCP/IP
*   **Default Port:** `11000`
*   **Handshake/Initialization:**
    To register the bot with the robot server:
    ```text
    name;{bot_name}\n
     (e.g., name;GPT\n)
    ```

### **Command Structure**
Commands are semicolon-delimited strings sent to the robot.

| Command Type | Format | Example |
| :--- | :--- | :--- |
| **Speak (TTS)** | `sota;say:{text}:rate={r}:pitch={p}:intonation={i}` | `sota;say:こんにちは:rate=10:pitch=13:intonation=13` |
| **End Turn** | `sota;addAction:requestMessage:sh;end_gpt` | Signals the robot to start listening for user input again. |

### **Receiving Data**
*   **Buffer Handling:** The client buffers incoming data until it sees the delimiter `GPTCmd`.
*   **Reset Signal:** If `GPTReset` is received, the current buffer is cleared (used to interrupt or reset state).
*   **Standard Message:** `result:{text}GPTCmd` (The text is the user's spoken string).

## 4. Operational Workflow (Loop)
1.  **Input (Hearing):**
    *   `STTClient` listens via microphone $\rightarrow$ VAD detects silence $\rightarrow$ Text.
    *   *OR* `SotaSocket` receives recognized text from the robot's onboard system.
2.  **Processing (Thinking):**
    *   `SimplePotatoBot` constructs a prompt with the specific Mode's instructions + Conversation History (last 10 turns).
    *   Sends to **Gemini 2.5 Flash**.
3.  **Output (Acting):**
    *   Response text is cleaned (newlines removed).
    *   Sentence is sent to Sota via `sota;say...`.
    *   "End Turn" signal sent to reopen microphone on the robot.

## 5. Key Files
*   `main.py`: **Story Mode** logic.
*   `main_2.py`: **Normal/New Year Mode** logic.
*   `sota_socket_interface.py`: Handles raw TCP communication and buffering.
*   `stt_client.py`: Handles local microphone input and Voice Activity Detection.
