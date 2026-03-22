"""
=============================================================================
Phi-4-mini Anomaly Detector — CPU Version with Statistical Pre-Filter
=============================================================================
Reads distance JSON from ESP32-S3 over USB Serial, runs a statistical
pre-filter to find real outliers, then passes a clean summary to
Phi-4-mini for reasoning about causes.

Requirements:
    pip install llama-cpp-python pyserial

Usage:
    python anomaly_detector_cpu.py --port COM8
    python anomaly_detector_cpu.py --port /dev/ttyUSB0
=============================================================================
"""

import serial
import json
import time
import argparse
import threading
import math
from collections import deque
from datetime import datetime

# =============================================================================
# Configuration
# =============================================================================
SERIAL_PORT     = "COM8"
BAUD_RATE       = 115200
WINDOW_SIZE     = 20
ANALYSIS_EVERY  = 10
SIGMA_THRESHOLD = 2.0     # Flag readings beyond this many standard deviations

# CPU performance tuning
N_THREADS  = 6
N_CTX      = 2048
MODEL_PATH = "./model/microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"

# =============================================================================
# Load Phi-4-mini via llama-cpp-python (CPU)
# =============================================================================
print("Loading Phi-4-mini-instruct (GGUF Q4_K_M) on CPU...")
print(f"Using {N_THREADS} threads | Context: {N_CTX} tokens\n")

from llama_cpp import Llama

llm = Llama(
    model_path   = MODEL_PATH,
    n_ctx        = N_CTX,
    n_threads    = N_THREADS,
    n_gpu_layers = 0,
    verbose      = False,
)
print("Model ready.\n")

# =============================================================================
# Rolling Window
# =============================================================================
window                  = deque(maxlen=WINDOW_SIZE)
new_since_last_analysis = 0

# =============================================================================
# Statistical Pre-Filter
# -----------------------------------------------------------------------------
# Calculates mean and standard deviation from valid readings in the window,
# then flags any reading that falls outside SIGMA_THRESHOLD standard deviations.
# Returns two strings ready to drop directly into the Phi prompt.
# =============================================================================
def build_stats_and_anomalies(readings: list):
    valid = [r for r in readings if r["valid"]]

    if len(valid) < 3:
        return "  Not enough valid readings for statistics.", "  None — insufficient data."

    # Mean
    mean = sum(r["cm"] for r in valid) / len(valid)

    # Standard deviation
    variance = sum((r["cm"] - mean) ** 2 for r in valid) / len(valid)
    std      = math.sqrt(variance)

    min_cm = min(r["cm"] for r in valid)
    max_cm = max(r["cm"] for r in valid)

    # Build stats string
    stats_str = (
        f"  Baseline mean : {mean:.3f} cm\n"
        f"  Std deviation : {std:.3f} cm\n"
        f"  Min reading   : {min_cm:.3f} cm\n"
        f"  Max reading   : {max_cm:.3f} cm\n"
        f"  Total readings: {len(readings)} ({len(valid)} valid, "
        f"{len(readings) - len(valid)} timeouts)"
    )

    # Flag outliers
    anomalies = []
    for i, r in enumerate(readings):
        if not r["valid"]:
            anomalies.append(
                f"  - Reading [{i+1:02d}] at t={r['ts']}ms | TIMEOUT | signal lost"
            )
        elif std > 0:
            sigma = (r["cm"] - mean) / std
            if abs(sigma) >= SIGMA_THRESHOLD:
                direction = "above" if sigma > 0 else "below"
                kind      = "spike" if sigma > 0 else "dip"
                anomalies.append(
                    f"  - Reading [{i+1:02d}] at t={r['ts']}ms | "
                    f"{r['cm']:.3f} cm | {abs(sigma):.1f}σ {direction} mean | {kind}"
                )

    anomalies_str = "\n".join(anomalies) if anomalies else "  None — all readings within normal range."

    return stats_str, anomalies_str


# =============================================================================
# Phi-4-mini Inference
# =============================================================================
def analyze_with_phi(readings: list) -> str:
    stats_str, anomalies_str = build_stats_and_anomalies(readings)

    # Phi-4-mini uses <|im_start|> / <|im_sep|> / <|im_end|> format
    prompt = f"""<|im_start|>system<|im_sep|>
You are an embedded systems anomaly detector analyzing ultrasonic distance sensor data from an ESP32-S3. The sensor measures distance in centimeters (valid range: 2–50 cm) with readings every 500ms. Be concise and structured.<|im_end|>
<|im_start|>user<|im_sep|>
Statistical summary of last {len(readings)} readings:
{stats_str}

Anomalies flagged by statistical pre-filter ({SIGMA_THRESHOLD}σ threshold):
{anomalies_str}

Tasks:
1. For each flagged anomaly, give a likely real-world cause.
2. If no anomalies were flagged, briefly confirm the signal looks healthy.
3. Rate overall signal quality: GOOD / DEGRADED / POOR and explain why in one sentence.
<|im_end|>
<|im_start|>assistant<|im_sep|>"""

    response = llm(
        prompt,
        max_tokens  = 300,
        temperature = 0.2,
        top_p       = 0.9,
        stop        = ["<|im_end|>", "<|im_start|>"],
        echo        = False,
    )

    return response["choices"][0]["text"].strip()


# =============================================================================
# Serial Reader (background thread)
# =============================================================================
def serial_reader(port: str, baud: int):
    global new_since_last_analysis

    print(f"Connecting to {port} at {baud} baud...")
    try:
        ser = serial.Serial(port, baud, timeout=2)
    except serial.SerialException as e:
        print(f"[ERROR] Could not open serial port: {e}")
        return

    print(f"Connected. Waiting for ESP32-S3...\n")

    while True:
        try:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if "status" in data:
                print(f"[ESP32-S3] {data}\n")
                continue

            ts    = data.get("ts", 0)
            cm    = data.get("cm", None)
            valid = data.get("valid", False)

            now = datetime.now().strftime("%H:%M:%S")
            if valid:
                print(f"  {now} | {cm:6.2f} cm")
            else:
                print(f"  {now} | TIMEOUT")

            window.append({"ts": ts, "cm": cm, "valid": valid})
            if valid:
                new_since_last_analysis += 1

        except Exception as e:
            print(f"[Serial error] {e}")
            time.sleep(1)


# =============================================================================
# Main
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=str, default=SERIAL_PORT,
                        help="Serial port (e.g. COM8 or /dev/ttyUSB0)")
    args = parser.parse_args()

    t = threading.Thread(target=serial_reader, args=(args.port, BAUD_RATE), daemon=True)
    t.start()

    print("=" * 60)
    print("  Phi-4-mini Anomaly Detector — CPU Mode")
    print(f"  Window: {WINDOW_SIZE} readings | Analyze every: {ANALYSIS_EVERY} readings")
    print(f"  Threads: {N_THREADS} | Sigma threshold: {SIGMA_THRESHOLD}σ")
    print("=" * 60)

    while True:
        time.sleep(1)

        if new_since_last_analysis >= ANALYSIS_EVERY and len(window) >= WINDOW_SIZE:
            new_since_last_analysis = 0
            snapshot = list(window)

            # Run pre-filter and show it before Phi responds
            stats_str, anomalies_str = build_stats_and_anomalies(snapshot)

            print("\n" + "=" * 60)
            print(f"  STATISTICAL PRE-FILTER ({len(snapshot)} readings)")
            print("=" * 60)
            print(stats_str)
            print(f"\n  Anomalies ({SIGMA_THRESHOLD}σ threshold):")
            print(anomalies_str)

            print("\n" + "-" * 60)
            print("  PHI-4-MINI ANALYSIS...")
            print("-" * 60)

            start  = time.time()
            result = analyze_with_phi(snapshot)
            elapsed = time.time() - start

            print(f"\n{result}")
            print(f"\n  [Analysis completed in {elapsed:.1f}s]")
            print("=" * 60 + "\n")

