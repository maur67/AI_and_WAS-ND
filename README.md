# IBM WAS ND Log Analyzer with Python and Ollama

An operational guide and Python 3 log analysis utility designed for **IBM WebSphere Application Server Network Deployment (WAS ND)** administrators and middleware specialists. It parses `SystemOut.log` and `SystemErr.log` files, strips runtime noise, deduplicates recurring error signatures via `SHA-256`, and leverages local LLM inference through **Ollama** (`qwen2.5-coder:0.5b`) to produce structured diagnostic reports without sending sensitive log data outside your environment.

## Repository Structure

```text
.
├── README.md                           # Repository overview and quick start
├── ibm-was-nd-log-analyzer-guide.md    # Full operational guide and source script
├── was_nd_log_analyzer.py              # script to analyze logs
├── LICENSE                             # MIT License
├── NOTICE                              # Third-party attributions and trademarks
└── .gitignore                          # Git ignore rules for Python, logs, and IDEs
└── assets   
      └── ibm-was-nd-log-analyzer.jpg   # Repository cover banner (1280x640px)
```

## Prerequisites & Quick Start

### Prerequisites

- **Python 3.8+**
- **Ollama** installed and running locally (`ollama serve`)
- Official Ollama Python client (`ollama`) and local model (`qwen2.5-coder:0.5b`)

***WARNING: in this Lab, ollama Is invoked in http so beware it is not a secure protocol***

### Quick Start

1. Install the Python client and pull the local model:

   ```bash
   pip install --upgrade ollama
   ollama pull qwen2.5-coder:0.5b
   ```

2. Extract `was_nd_log_analyzer.py` from the [Operational Guide](./ibm-was-nd-log-analyzer-guide.md) and run it against your WAS ND logs:

   ```bash
   python3 was_nd_log_analyzer.py      --system-out /path/to/SystemOut.log      --system-err /path/to/SystemErr.log      --output report_was_nd.md
   ```

> [!IMPORTANT]
> Always cross-check detected IBM WAS message codes (`SRVE`, `J2CA`, `WTRN`, `CWWSR`, `ADMN`) with official IBM documentation and correlate timestamps with `logs/ffdc/` dumps when troubleshooting production incidents.

## Documentation

- **[Operational Guide and Log Analysis Script for IBM WebSphere Application Server ND](./ibm-was-nd-log-analyzer-guide.md)** — Complete architecture, regex normalization pipeline, Ollama parameter tuning, full Python 3 script, and verification best practices.

## License & Disclaimer

This repository is licensed under the **MIT License** — see the [`LICENSE`](./LICENSE) file for full terms.

For third-party software attributions and trademark notices (including IBM WebSphere Application Server, Ollama, Python, Java, and Jakarta), refer to the [`NOTICE`](./NOTICE) file.
