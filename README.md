# Gemini Performance Monitor 🚀

A robust, lightweight performance monitoring tool for Google Gemini models. This tool benchmarks various models based on speed (Tokens per Second), Latency, and Cost, providing both console output and visual reports.

## Features ✨

- **Multi-Model Benchmarking**: Test multiple Gemini models in a single run.
- **Speed & Latency Metrics**: Real-time measurement of Tokens Per Second (TPS) and Round Trip Time (RTT).
- **Full JSON Logging**: Captures and stores full request and response API payloads in SQLite.
- **Cost Estimation**: Automatic cost calculation based on the latest Gemini pricing (Feb 2026).
- **Visual Reports**: Generate professional PNG charts comparing performance metrics.
- **Smart Caching**: Detects recent tests to save on API usage and time.
- **SDK v1 Integration**: Built using the modern `google-genai` SDK.
- **GitHub Ready**: Secure handling of API keys and clean localization.

## Installation 🛠️

1. **Clone the repository**:
   ```bash
   git clone https://github.com/phyrexia/gemini-performance-monitor.git
   cd gemini-performance-monitor
   ```

2. **Install dependencies**:
   ```bash
   pip install google-genai matplotlib numpy
   ```

3. **Configure API Key**:
   Create a file named `apikey.txt` in the root directory and paste your [Google Gemini API Key](https://aistudio.google.com/app/apikey).
   *(The file is automatically ignored by git for security).*

## Usage 🚀

Run the monitor using Python:
```bash
python performance_monitor.py
```

### Options:
- **Filtering**: Enter keywords like `pro`, `lite`, or `3` to filter available models.
- **Visualization**: Choose `y` at the end of the benchmark to generate `performance_report.png`.

## Project Structure 📁

- `performance_monitor.py`: Main script for benchmarking and visualization.
- `apikey.txt`: Secure storage for your API Key (not included in repo).
- `llm_performance.db`: SQLite database for historical data (not included in repo).
- `.gitignore`: Configured to keep your data and secrets safe.

## License 📄
MIT License - feel free to use and improve!
