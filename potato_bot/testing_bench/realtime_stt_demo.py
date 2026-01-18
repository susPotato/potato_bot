# realtime_stt_demo.py
"""
Simple real‑time STT demo using the DualPotatoRecorder from the
dual_stt_experiment script. It records from the microphone, runs two
models in parallel, and prints the consensus transcription to the console.
"""

import sys
import os
import time
from rich.console import Console
from rich.panel import Panel
from rich.live import Live
from rich.layout import Layout

# Add the path where dual_stt_experiment.py lives
sys.path.append(r"C:\\Users\\potato\\stt_workbench\\potato_test")
from dual_stt_experiment import DualPotatoRecorder, get_consensus, MODEL_A_NAME, MODEL_B_NAME


def make_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body"),
        Layout(name="footer", size=10),
    )
    layout["body"].split_row(
        Layout(name="left", ratio=1),
        Layout(name="right", ratio=1),
    )
    return layout


def main():
    console = Console()
    layout = make_layout()
    layout["header"].update(Panel("🥔 Real‑time Dual STT Demo", style="bold green", justify="center"))

    recorder = DualPotatoRecorder()
    recorder.start()

    sentence_buffer = []
    last_text_time = 0
    try:
        with Live(layout, refresh_per_second=4, screen=True) as live:
            while True:
                result = recorder.get_result(timeout=0.1)
                if result:
                    # Show raw model outputs
                    text_a = result["text_a"]
                    text_b = result["text_b"]
                    layout["left"].update(Panel(text_a, title=f"Model A ({MODEL_A_NAME})", border_style="blue"))
                    layout["right"].update(Panel(text_b, title=f"Model B ({MODEL_B_NAME})", border_style="cyan"))
                    # Consensus
                    consensus, _ = get_consensus(text_a, text_b)
                    layout["footer"].update(Panel(consensus, title="Consensus", border_style="green"))
                    sentence_buffer.append(consensus)
                    last_text_time = time.time()
                # Simple turn‑end detection (optional)
                if sentence_buffer and (time.time() - last_text_time > 5.0) and not recorder.is_speaking:
                    final = " ".join(sentence_buffer)
                    console.log(f"[bold magenta]TURN END:[/bold magenta] {final}")
                    sentence_buffer.clear()
    except KeyboardInterrupt:
        recorder.shutdown()

if __name__ == "__main__":
    main()
