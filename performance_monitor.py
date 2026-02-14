import os
import sys
import time
import sqlite3
import json
from datetime import datetime

# Packages must be installed in the current environment to avoid binary compatibility issues (grpcio).

from google import genai
from typing import Dict, Any
import matplotlib.pyplot as plt
import numpy as np

# Use non-interactive backend for server/terminal environments
import matplotlib
matplotlib.use('Agg')

# Pricing Configuration (February 2026 - User provided data)
# Prices per 1M tokens (USD)
PRICING = {
    # 3.0 Family
    "gemini-3.0-pro": {"in_low": 2.00, "out_low": 12.00, "in_high": 4.00, "out_high": 18.00},
    "gemini-3.0-flash": {"input": 0.50, "output": 3.00},
    # 2.5 Family
    "gemini-2.5-pro": {"in_low": 1.25, "out_low": 10.00, "in_high": 2.50, "out_high": 15.00},
    "gemini-2.5-flash": {"input": 0.30, "output": 2.50},
    "gemini-2.5-flash-lite": {"input": 0.10, "output": 0.40},
    # 1.5 Family (Legacy/Eco)
    "gemini-1.5-pro": {"input": 1.25, "output": 5.00},
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-1.5-flash-8b": {"input": 0.0375, "output": 0.15},
}

class GeminiProxy:
    def __init__(self, api_key: str, db_path: str = "llm_performance.db"):
        self.client = genai.Client(api_key=api_key)
        
        # If path is relative, place it in the same directory as the script
        if not os.path.isabs(db_path):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            self.db_path = os.path.join(base_dir, db_path)
        else:
            self.db_path = db_path
            
        self._init_db()

    def _init_db(self):
        """Creates the logs table if it doesn't exist and migrates columns."""
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                CREATE TABLE IF NOT EXISTS model_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME,
                    model_name TEXT,
                    prompt TEXT,
                    full_response TEXT,
                    latency_seconds REAL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    tokens_per_sec REAL,
                    cost_usd REAL,
                    request_json TEXT,
                    response_json TEXT
                )
            ''')
            # Check for new columns and add them if missing
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(model_logs)")
            columns = [column[1] for column in cursor.fetchall()]
            if "request_json" not in columns:
                conn.execute("ALTER TABLE model_logs ADD COLUMN request_json TEXT")
            if "response_json" not in columns:
                conn.execute("ALTER TABLE model_logs ADD COLUMN response_json TEXT")

    def _calculate_cost(self, model: str, input_t: int, output_t: int) -> float:
        """Calculates cost based on processed tokens, searching for the best match."""
        m_id = model.lower().replace("models/", "")
        
        # Search strategy: exact match or by prefix/keyword
        base = None
        for key in PRICING:
            if key in m_id:
                base = PRICING[key]
                break
        
        if not base:
            # Fallback to Flash 2.5 if no match
            base = PRICING.get("gemini-2.5-flash", {"input": 0, "output": 0})

        # Context window pricing handling (Pro models)
        total_ctx = input_t + output_t
        if "in_low" in base:
            # If total context exceeds 200k tokens
            if total_ctx > 200_000:
                in_p, out_p = base["in_high"], base["out_high"]
            else:
                in_p, out_p = base["in_low"], base["out_low"]
        else:
            in_p, out_p = base["input"], base["output"]

        cost = ((input_t / 1_000_000) * in_p) + \
               ((output_t / 1_000_000) * out_p)
        return round(cost, 6)

    def query(self, model_id: str, prompt: str, temperature: float = 0.7):
        # Latency: Total Round Trip Time (from request start to full response received)
        start_time = time.perf_counter()
        
        config = {'temperature': temperature}
        request_payload = {
            "model": model_id,
            "contents": prompt,
            "config": config
        }

        # Call execution with the SDK
        response = self.client.models.generate_content(
            model=model_id,
            contents=prompt,
            config=config
        )
        
        end_time = time.perf_counter()
        
        # Metrics
        latency = end_time - start_time
        usage = response.usage_metadata
        in_tokens = usage.prompt_token_count
        out_tokens = usage.candidates_token_count
        
        # TPS: Generated Output tokens / Total latency
        tps = out_tokens / latency if latency > 0 else 0
        cost = self._calculate_cost(model_id, in_tokens, out_tokens)

        # Serialize payloads
        req_json = json.dumps(request_payload)
        # The new SDK response objects often have a way to export to dict/json
        try:
            resp_json = response.model_dump_json()
        except AttributeError:
            resp_json = str(response)

        # Log to DB
        self._log_to_db(
            model_id, prompt, response.text, latency, in_tokens, out_tokens, tps, cost, req_json, resp_json
        )

        return {
            "response": response.text,
            "metrics": {
                "tps": f"{tps:.2f} tokens/s",
                "latency": f"{latency:.2f}s",
                "tokens": f"{in_tokens}/{out_tokens}",
                "cost": f"${cost:.6f}"
            }
        }

    def list_available_models(self):
        """Lists models that support content generation, filtering out image-specific ones."""
        models = []
        excluded_keywords = ['image', 'vision', 'pdf']
        for m in self.client.models.list():
            if 'generateContent' in m.supported_actions:
                # Filter out models that seem to be image/vision specific
                if not any(kw in m.name.lower() for kw in excluded_keywords):
                    models.append(m.name)
        return models

    def _check_recent_test(self, model_id: str, prompt: str):
        """Checks if the same model and prompt were tested in the last 10 days."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            query = """
                SELECT timestamp, latency_seconds, tokens_per_sec 
                FROM model_logs 
                WHERE model_name = ? AND prompt = ? 
                AND datetime(timestamp) >= datetime('now', '-10 days')
                ORDER BY timestamp DESC LIMIT 1
            """
            cursor.execute(query, (model_id, prompt))
            return cursor.fetchone()

    def run_benchmark(self, prompt: str, models: list = None):
        """Executes a benchmark over a list of models focusing on speed."""
        if not models:
            models = ["models/gemini-2.5-flash", "models/gemini-2.5-pro"]
        
        print(f"\n📊 PERFORMANCE MONITOR - Prompt: '{prompt}'")
        results = {}
        for model_id in models:
            # Check for recent test
            recent = self._check_recent_test(model_id, prompt)
            if recent:
                timestamp, lat, tps = recent
                print(f"\n⚠️ Model {model_id} was already tested on {timestamp}")
                print(f"   (Previous results: {tps:.2f} tokens/s, Latency: {lat:.2f}s)")
                option = input(f"   Do you want to repeat the test for {model_id}? (y/n): ").lower()
                if option != 'y':
                    print(f"⏭️  Skipping {model_id}...")
                    # Include historical data in results for consistent reporting and charting
                    results[model_id] = {
                        "tps": f"{tps:.2f} tokens/s",
                        "latency": f"{lat:.2f}s",
                        "cost": f"${self._calculate_cost(model_id, 0, 0):.6f}", # Placeholder cost or we could store historical cost
                        "info": "Historical (last 10 days)"
                    }
                    continue

            print(f"⌛ Measuring speed on {model_id}...")
            try:
                res = self.query(model_id, prompt)
                results[model_id] = res["metrics"]
            except Exception as e:
                results[model_id] = {"error": str(e)}
        
        return results

    def export_performance_charts(self, results: Dict[str, Any], filename: str = "performance_report.png"):
        """Generates a PNG report with TPS, Latency, and Cost comparisons."""
        models = [m for m in results if "tps" in results[m]]
        if not models:
            print("⚠️ No data available to generate charts.")
            return

        tps_values = [float(results[m]["tps"].split()[0]) for m in models]
        latency_values = [float(results[m]["latency"].rstrip('s')) for m in models]
        cost_values = [float(results[m]["cost"].lstrip('$')) for m in models]
        
        # Shorten model names for display
        display_names = [m.replace("models/", "").replace("gemini-", "G-") for m in models]

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 15))
        plt.subplots_adjust(hspace=0.4)

        # 1. TPS Chart (Higher is better)
        colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
        bars1 = ax1.bar(display_names, tps_values, color=colors)
        ax1.set_title("Speed Comparison (Tokens per Second)", fontsize=14, fontweight='bold')
        ax1.set_ylabel("TPS")
        ax1.grid(axis='y', linestyle='--', alpha=0.7)
        ax1.bar_label(bars1, fmt='%.2f')

        # 2. Latency Chart (Lower is better)
        bars2 = ax2.bar(display_names, latency_values, color=colors, alpha=0.8)
        ax2.set_title("Latency Comparison (Seconds)", fontsize=14, fontweight='bold')
        ax2.set_ylabel("Seconds")
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        ax2.bar_label(bars2, fmt='%.2fs')

        # 3. Cost Chart (Lower is better)
        bars3 = ax3.bar(display_names, cost_values, color=colors, alpha=0.6)
        ax3.set_title("Cost for 1M Tokens (Estimated USD)", fontsize=14, fontweight='bold')
        ax3.set_ylabel("USD")
        ax3.grid(axis='y', linestyle='--', alpha=0.7)
        ax3.bar_label(bars3, fmt='$%.4f')

        # Add afooter
        plt.figtext(0.5, 0.02, f"Report generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 
                    ha="center", fontsize=10, bbox={"facecolor":"orange", "alpha":0.5, "pad":5})

        base_dir = os.path.dirname(os.path.abspath(__file__))
        save_path = os.path.join(base_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Visual report saved to: {save_path}")
        print(f"   (Included {len(models)} models in the chart)")
        plt.close()

    def _log_to_db(self, model, prompt, resp, latency, in_t, out_t, tps, cost, req_json=None, resp_json=None):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute('''
                INSERT INTO model_logs 
                (timestamp, model_name, prompt, full_response, latency_seconds, input_tokens, output_tokens, tokens_per_sec, cost_usd, request_json, response_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (datetime.now().isoformat(), model, prompt, resp, latency, in_t, out_t, tps, cost, req_json, resp_json))

# --- Example Usage ---
def load_api_key():
    """Loads API key from environment or apikey.txt."""
    key = os.environ.get("GOOGLE_API_KEY")
    if key:
        return key
    
    # Look for apikey.txt in the same directory as the script
    base_dir = os.path.dirname(os.path.abspath(__file__))
    key_path = os.path.join(base_dir, "apikey.txt")
    
    try:
        with open(key_path, "r") as f:
            return f.read().strip()
    except FileNotFoundError:
        print(f"❌ Error: GOOGLE_API_KEY NOT found in env OR at {key_path}")
        return None

if __name__ == "__main__":
    API_KEY = load_api_key()
    if not API_KEY:
        sys.exit(1)
        
    PROXY = GeminiProxy(api_key=API_KEY)
    
    # 1. Show available models
    print("Available models in AI Studio (Text-only):")
    try:
        available = PROXY.list_available_models()
        for m in available:
            print(f" - {m}")
    except Exception as e:
        print(f"Error listing models: {e}")
        available = []

    # 2. Benchmark Configuration
    fixed_prompt = "Generate a short science fiction story of approximately 100 tokens."
    print("\n--- BENCHMARK CONFIGURATION ---")
    filter_kw = input("Enter a keyword to choose models (e.g., '3', '2.5', 'pro', 'lite') or press Enter for defaults: ").lower()
    
    if filter_kw:
        models_to_test = [m for m in available if filter_kw in m.lower()]
        if not models_to_test:
            print(f"⚠️ No models found matching '{filter_kw}'.")
            models_to_test = []
    else:
        # Defaults if no filter
        models_to_test = ["models/gemini-2.5-flash", "models/gemini-1.5-flash"]
        models_to_test = [m for m in models_to_test if m in available]
    
    if models_to_test:
        print(f"Selected models: {models_to_test}")
        results = PROXY.run_benchmark(fixed_prompt, models_to_test)
        
        print("\n--- FINAL RESULTS ---")
        for mod, metrics in results.items():
            print(f"Model: {mod} -> {metrics}")
            
        # 3. Visualization Option
        ans = input("\n📊 Would you like to generate a visual performance report? (y/n): ").lower()
        if ans == 'y':
            PROXY.export_performance_charts(results)
    else:
        print("\n❌ No models selected for benchmark.")