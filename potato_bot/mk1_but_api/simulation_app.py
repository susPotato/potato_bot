import os
import sys
import threading
import time
import json
import uuid
from flask import Flask, render_template, jsonify, Response, request

# Add current directory to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from main import SimplePotatoBot
from simulation_agent import TesterBot

app = Flask(__name__)

# State
simulation_running = False
conversation_log = []
latest_update_index = 0
potato_bot = None
tester_bot = None
MAX_TURNS = 14
simulation_thread = None
stop_signal = False

# Ensure logs directory exists
LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "simulation_logs")
os.makedirs(LOGS_DIR, exist_ok=True)

def reset_simulation():
    global potato_bot, tester_bot, conversation_log, latest_update_index, simulation_running, stop_signal
    potato_bot = SimplePotatoBot()
    tester_bot = TesterBot()
    conversation_log = []
    latest_update_index = 0
    simulation_running = False
    stop_signal = False

def run_simulation_logic():
    global simulation_running, conversation_log, latest_update_index, stop_signal
    
    simulation_running = True
    stop_signal = False
    
    simulations_to_run = 5
    current_sim_index = 0
    
    while current_sim_index < simulations_to_run and not stop_signal:
        print(f"--- Starting Simulation {current_sim_index + 1}/{simulations_to_run} ---")
        
        # Reset Context for this run (except logs which we might want to keep or clear? 
        # Requirement: "every simulation should be a fresh onew that don't have context of the old one")
        # We will reset the bot and tester, but we need to handle the UI log. 
        # Let's emit a "Simulation X Started" message in the log.
        
        global potato_bot, tester_bot
        potato_bot = SimplePotatoBot()
        tester_bot = TesterBot()
        
        # NOTE: We do NOT clear 'conversation_log' global completely here, 
        # otherwise the frontend might miss previous history if it polls.
        # But usually a "fresh" start means the UI also clears? 
        # The user said "start the convo...". 
        # If we run 5 times automatically, the UI should probably show all of them sequentially?
        # Or should we clear the UI? "every simulation should be a fresh onew". 
        # Let's append a separator in the UI.
        
        conversation_log.append({"speaker": "System", "message": f"--- Simulation {current_sim_index + 1} Start ---", "turn": 0})
        
        current_turn = 0
        user_input = "こんにちは" # Japanese greeting
        
        # Run one conversation
        while current_turn < MAX_TURNS and not stop_signal:
            
            # 1. User (Tester) Turn
            if current_turn > 0:
                # Build history for Tester - ONLY current simulation
                # We need to filter conversation_log to only include current run?
                # Actually, simpler: keep a local history for the agent.
                local_history = [entry for entry in conversation_log if entry.get("sim_id") == current_sim_index]
                history_str = "\n".join([f"{e['speaker']}: {e['message']}" for e in local_history if e['speaker'] != "System"])
                
                print(f"DEBUG: Tester generating reply...")
                user_input = tester_bot.generate_reply(history_str)
            
            # Log User Input
            conversation_log.append({"speaker": "User", "message": user_input, "turn": current_turn + 1, "sim_id": current_sim_index})
            print(f"User: {user_input}")
            
            if stop_signal: break

            # 2. Sota (PotatoBot) Turn
            # Reset logs in bot if needed, but 'SimplePotatoBot' is new every time.
            print(f"DEBUG: PotatoBot processing: {user_input}")
            sota_response, _ = potato_bot.get_response(user_input)
            
            # Log Sota Response
            conversation_log.append({"speaker": "Sota", "message": sota_response, "turn": current_turn + 1, "sim_id": current_sim_index})
            print(f"Sota: {sota_response}")
            
            current_turn += 1
            time.sleep(1) # Small delay
            
        # End of one simulation
        save_log(current_sim_index + 1)
        conversation_log.append({"speaker": "System", "message": f"--- Simulation {current_sim_index + 1} End ---", "turn": 0})
        current_sim_index += 1
        time.sleep(2) # Pause between simulations

    simulation_running = False
    print("All Simulations Ended.")

def save_log(sim_index):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    filename = f"simulation_{timestamp}_run{sim_index}.json"
    filepath = os.path.join(LOGS_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        # Save only current run? Or all? User said "save the convolog".
        # Let's save the whole log so far, or just the current run.
        # "every simulation should be a fresh one". Let's save just the current run.
        current_run_log = [e for e in conversation_log if e.get("sim_id") == (sim_index - 1)]
        json.dump(current_run_log, f, ensure_ascii=False, indent=2)
    print(f"Log saved to {filepath}")

@app.route("/")
def index():
    return render_template("simulation.html")

@app.route("/api/start", methods=["POST"])
def start_simulation():
    global simulation_thread
    if simulation_running:
        return jsonify({"error": "Simulation already running"}), 400
    
    reset_simulation()
    simulation_thread = threading.Thread(target=run_simulation_logic)
    simulation_thread.start()
    return jsonify({"status": "started"})

@app.route("/api/stop", methods=["POST"])
def stop_simulation():
    global stop_signal
    stop_signal = True
    return jsonify({"status": "stopping"})

@app.route("/api/updates")
def get_updates():
    global latest_update_index
    new_messages = conversation_log[latest_update_index:]
    latest_update_index = len(conversation_log)
    
    return jsonify({
        "messages": new_messages,
        "running": simulation_running,
        "turn_count": len(conversation_log) // 2
    })

if __name__ == "__main__":
    app.run(port=5001, debug=True)
