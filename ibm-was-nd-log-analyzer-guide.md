# Operational Guide and Log Analysis Script for IBM WebSphere Application Server ND

![IBM WAS ND Log Analyzer Cover](./assets/ibm-was-nd-log-analyzer.jpg)

A technical guide and Python 3 diagnostic utility for analyzing `SystemOut.log` and `SystemErr.log` files in **IBM WebSphere Application Server Network Deployment (WAS ND)** using regex-based noise normalization, `SHA-256` signature deduplication, and local LLM inference via **Ollama**.

## Table of Contents

- [1. Architecture and Analysis Strategy](#1-architecture-and-analysis-strategy)
  - [Processing Pipeline](#processing-pipeline)
  - [Ollama Inference Parameter Optimization](#ollama-inference-parameter-optimization)
- [2. Environment and Ollama Model Setup](#2-environment-and-ollama-model-setup)
- [3. Python 3 Script (`was_nd_log_analyzer.py`)](#3-python-3-script-was_nd_log_analyzerpy)
- [4. Usage Examples](#4-usage-examples)
  - [Analyze `SystemOut.log` Only](#analyze-systemoutlog-only)
  - [Combined Analysis (`SystemOut.log` + `SystemErr.log`) with Report Export](#combined-analysis-systemoutlog--systemerrlog-with-report-export)
- [5. Verification Best Practices in WAS ND Environments](#5-verification-best-practices-in-was-nd-environments)
- [6. Third-Party Trademarks](#6-third-party-trademarks)

---

## 1. Architecture and Analysis Strategy

Analyzing `SystemOut.log` and `SystemErr.log` files in **IBM WebSphere Application Server Network Deployment (WAS ND)** requires isolating the actual error signature from runtime noise. Timestamps, hexadecimal thread IDs, PIDs/process IDs, memory references, and repeated stack traces can quickly saturate the context window of compact local models such as `qwen2.5-coder:0.5b`, increasing the risk of inaccurate responses or hallucinations.

***WARNING: in this Lab, ollama Is invoked in http so beware it is not a secure protocol***

### Processing Pipeline

1. **Multi-file Ingestion:** Native support for `SystemOut.log` and optional integration with `SystemErr.log` (useful for capturing unhandled exceptions and output directed to `stderr`).
2. **Block Extraction:** Automatic identification of lines containing IBM WAS message codes (e.g., `[A-Z]{4}[0-9]{4}[EW]`), `E` (Error) or `W` (Warning) severity levels, and Java/Jakarta exceptions (`Exception`, `Error`, `Caused by:`).
3. **Anti-noise Filter (Normalization):** Regular expression-based removal of timestamps, variable thread IDs, PIDs/Process IDs, object instance addresses (`@1a2b3c4d`), UUIDs, and session or correlation IDs, while preserving class names, WAS message codes, and relevant stack trace lines.
4. **Hash-based Deduplication (`SHA-256`):** Computation of a unique fingerprint on the normalized block to group identical occurrences, count their frequency, and avoid redundant calls to the model.

### Ollama Inference Parameter Optimization

To maximize determinism, speed, and adherence to the source text with a compact `0.5b`-parameter model (`qwen2.5-coder:0.5b`), the script explicitly configures the following inference options:

| Parameter | Value | Operational Purpose |
| :--- | :--- | :--- |
| `temperature` | `0.0` | Eliminates randomness in token selection, reducing hallucinations on message codes and class names. |
| `top_p` | `0.9` | Limits lexical dispersion during token sampling. |
| `repeat_penalty` | `1.15` | Prevents repetitive loops in the generated diagnostic output. |
| `num_ctx` | `4096` | Balanced context window size to fit a single normalized block and system instructions with low latency. |
| `num_predict` | `512` | Caps the maximum response length to keep the report concise and focused. |

---

```bash
# 1. Download and automatically install the Ollama daemon
curl -fsSL https://ollama.com/install.sh | sh

# 2. Configure environment variables for performance
export OLLAMA_KEEP_ALIVE=24h
export OLLAMA_NUM_PARALLEL=1

# 3. Pull the specialized qwen2.5-coder:0.5b model
ollama pull qwen2.5-coder:0.5b

# 4. Run a quick functional check with an IBM MQ error code
ollama run qwen2.5-coder:0.5b "analyze error WTRN0017W"
```
> [!Note]
> #### ***The official installation script 'install.sh' performs the following operations, among others:*** ####
> #### ***1. Installs the Ollama binaries.*** ####
> #### ***2. Creats the ollama system user.*** ####
> #### ***3. Creats the ollama.service service.*** ####
> #### ***4. Configurs the service to start automatically.*** ####
> #### ***5. Starts the service through systemd.*** ####
> #### ***6. launchs the listener at http://localhost:11434*** ####

---

##  2. System Requirements and Python Environment

### Hardware Specifications (Resource Footprint)

| Hardware Resource | Minimum Spec (Low-Resource) | Standard Production Profile | Efficiency Advantage |
| :--- | :--- | :--- | :--- |
| **CPU / Processor** | 1 vCPU (x86_64 / ARM64) | 2 vCPU (max usage < 5%) | Fast inference with a 0.5B-parameter SLM |
| **RAM / Memory** | 512 MB - 1 GB total RAM | 2 GB total RAM | Python script < 100 MB; SLM model ~390 MB |
| **Disk / Storage** | 2 GB total storage | 5 GB SSD storage | Instant loading from disk |

### Library Installation and Virtual Environment

```bash
# Update system packages and create a virtual environment
sudo apt update && sudo apt install -y python3 python3-pip python3-venv build-essential
python3 -m venv mq_ai_env
source mq_ai_env/bin/activate

# Upgrade packaging tools and install dependencies
pip install --upgrade pip setuptools wheel
pip install --upgrade --index-url https://pypi.org/simple/ send2trash
pip install requests urllib3 ollama

# Verify the environment
python3 -c "import requests, urllib3, ollama, send2trash; print('Linux Setup: OK')"
```
> [!WARNING]
> ### ***In this Lab, ollama is invoked in http so beware it is not a secure protocol*** ### 

---

## 3. Python 3 Script (`was_nd_log_analyzer.py`)

Save the following code to a file named `was_nd_log_analyzer.py`:

```python
#!/usr/bin/env python3
"""
IBM WebSphere Application Server ND Log Analyzer (SystemOut.log / SystemErr.log)
based on log normalization, SHA-256 deduplication, and local inference via Ollama.
"""

import argparse
import hashlib
import re
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Optional

import ollama


MODEL_NAME = "qwen2.5-coder:0.5b"

OLLAMA_OPTIONS = {
    "temperature": 0.0,
    "top_p": 0.9,
    "repeat_penalty": 1.15,
    "num_ctx": 4096,
    "num_predict": 512,
}

# Typical WAS ND log header pattern (e.g., [12/01/26 19:10:05:123 CET] 0000002a SystemErr     R ...)
WAS_HEADER_RE = re.compile(
    r"^\[(?P<ts>\d{1,2}/\d{1,2}/\d{2,4}\s+\d{2}:\d{2}:\d{2}:\d{3}(?:\s+[A-Z]{2,5})?)\]\s+"
    r"(?P<thread>[0-9a-fA-F]{6,16})\s+"
    r"(?P<logger>\S+)\s+"
    r"(?P<level>[A-Z])\s+"
    r"(?P<msg>.*)$"
)

# Lines indicating the start or continuation of a relevant error/warning event
TRIGGER_RE = re.compile(
    r"(\b[A-Z]{4}\d{4}[EW]\b|"
    r"\b[A-Za-z0-9_.$]+(?:Exception|Error)\b|"
    r"^\s*at\s+[A-Za-z0-9_.$]+\(|"
    r"^\s*Caused by:)"
)

# Variable runtime tokens to strip before computing the deduplication hash
NOISE_PATTERNS = [
    # Various timestamp formats
    (re.compile(r"\[\d{1,2}/\d{1,2}/\d{2,4}\s+\d{2}:\d{2}:\d{2}:\d{3}(?:\s+[A-Z]{2,5})?\]"), "[TS]"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"), "[TS]"),
    # Thread ID / PID / Process ID / hex addresses and object hashes @1a2b3c
    (re.compile(r"@[0-9a-fA-F]{5,16}\b"), "@[OBJ]"),
    (re.compile(r"\b(?:pid|PID|processId|Process ID|threadId)\s*[:=]\s*\d+\b", re.IGNORECASE), "[ID]"),
    (re.compile(r"(?<!\w)[0-9a-fA-F]{8}(?=\s+(?:SystemOut|SystemErr|Servlet|WTRN|CWWSR|SRVE|J2CA|PMGR)\b)"), "[TID]"),
    # UUID / Session ID / Correlation ID
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "[UUID]"),
    (re.compile(r"\b(?:session|correlation|request|tx)[_-]?id\s*[:=]\s*[A-Za-z0-9._-]+\b", re.IGNORECASE), "[CORR_ID]"),
]


def normalize_error_block(block: str) -> str:
    """Strips variable data (timestamps, IDs, object references) to isolate the error signature."""
    cleaned = block.strip()
    for pattern, replacement in NOISE_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)

    # Collapse redundant spaces and blank lines while preserving line structure
    normalized_lines = []
    for line in cleaned.splitlines():
        compact = re.sub(r"\s+", " ", line).strip()
        if compact:
            normalized_lines.append(compact)

    # Cap normalized block length to prevent context overflow
    return "\n".join(normalized_lines[:25])


def compute_signature_hash(normalized_block: str) -> str:
    """Computes a truncated SHA-256 hash of the normalized error block."""
    return hashlib.sha256(normalized_block.encode("utf-8")).hexdigest()[:16]


def extract_unique_errors(log_paths: List[Path], encoding: str = "utf-8") -> Dict[str, dict]:
    """
    Extracts errors and exceptions from one or more WAS ND log files,
    applying noise filtering and hash-based deduplication.
    """
    unique_entries: Dict[str, dict] = OrderedDict()

    for log_path in log_paths:
        if not log_path.exists() or not log_path.is_file():
            print(f"[WARNING] File not found or invalid: {log_path}", file=sys.stderr)
            continue

        current_block: List[str] = []
        capturing = False

        with log_path.open("r", encoding=encoding, errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.rstrip("\r\n")
                header_match = WAS_HEADER_RE.match(line)

                # When a new WAS log entry starts, flush any previously captured block
                if header_match:
                    if capturing and current_block:
                        _record_block(unique_entries, "\n".join(current_block), log_path.name)
                    current_block = [line]
                    level = header_match.group("level")
                    msg = header_match.group("msg")
                    capturing = (level in ("E", "W")) or bool(TRIGGER_RE.search(msg))
                else:
                    # Continuation line or standalone stack trace without a WAS header
                    if capturing:
                        current_block.append(line)
                    elif TRIGGER_RE.search(line):
                        current_block = [line]
                        capturing = True

        if capturing and current_block:
            _record_block(unique_entries, "\n".join(current_block), log_path.name)

    return unique_entries


def _record_block(unique_entries: Dict[str, dict], raw_block: str, source_file: str) -> None:
    """Updates the unique exceptions dictionary using the normalized block hash."""
    normalized = normalize_error_block(raw_block)
    if not normalized:
        return

    sig_hash = compute_signature_hash(normalized)
    if sig_hash not in unique_entries:
        unique_entries[sig_hash] = {
            "hash": sig_hash,
            "count": 1,
            "sources": {source_file},
            "normalized": normalized,
        }
    else:
        unique_entries[sig_hash]["count"] += 1
        unique_entries[sig_hash]["sources"].add(source_file)


def build_ollama_prompt(entry: dict) -> str:
    """Builds a structured, constrained prompt to minimize hallucinations."""
    sources_str = ", ".join(sorted(entry["sources"]))
    return (
        "You are an IBM WebSphere Application Server Network Deployment (WAS ND) technical specialist.\n"
        "Analyze ONLY the normalized log block below. DO NOT invent error codes, "
        "classes, parameters, or root causes not supported by the text or official IBM WAS ND documentation.\n"
        "If the snippet is insufficient for a definitive diagnosis, state so explicitly.\n\n"
        f"Signature Hash: {entry['hash']} | Occurrences: {entry['count']} | File(s): {sources_str}\n"
        "--- NORMALIZED LOG ---\n"
        f"{entry['normalized']}\n"
        "--- END LOG ---\n\n"
        "Respond in English concisely and professionally using these exact two sections:\n"
        "1. Exception / Error to Diagnose: state the WAS message code (if present), "
        "involved exception/class, and probable cause.\n"
        "2. Remediation Actions: list concrete checks and operational steps on WAS ND "
        "(configuration, resources, JVM, network/security, or correlated logs)."
    )


def diagnose_entries(entries: Dict[str, dict], model: str = MODEL_NAME) -> List[str]:
    """Sends each deduplicated signature to Ollama and compiles the diagnostic report."""
    report_sections: List[str] = []

    for idx, (_, entry) in enumerate(entries.items(), start=1):
        prompt = build_ollama_prompt(entry)
        try:
            response = ollama.chat(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "IBM WebSphere Application Server ND technical assistant. "
                            "Provide brief, accurate answers free of unsupported speculation."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                options=OLLAMA_OPTIONS,
            )
            content = response.get("message", {}).get("content", "").strip()
        except Exception as exc:
            content = (
                f"1. Exception / Error to Diagnose: error invoking Ollama ({exc}).\n"
                "2. Remediation Actions: verify that the Ollama daemon is running and the model is installed."
            )

        section = (
            f"### #{idx} — Signature `{entry['hash']}` (Occurrences: {entry['count']} | "
            f"Source: {', '.join(sorted(entry['sources']))})\n\n"
            f"{content}"
        )
        report_sections.append(section)

    return report_sections


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnose IBM WAS ND SystemOut.log (and optionally SystemErr.log) using Ollama."
    )
    parser.add_argument(
        "--system-out",
        required=True,
        type=Path,
        help="Path to the SystemOut.log file",
    )
    parser.add_argument(
        "--system-err",
        type=Path,
        default=None,
        help="Optional path to the SystemErr.log file to analyze in addition",
    )
    parser.add_argument(
        "--model",
        default=MODEL_NAME,
        help=f"Ollama model to use (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional file path to save the Markdown report",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8",
        help="Log file character encoding (default: utf-8)",
    )
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()

    log_files: List[Path] = [args.system_out]
    if args.system_err is not None:
        log_files.append(args.system_err)

    entries = extract_unique_errors(log_files, encoding=args.encoding)
    if not entries:
        print("No relevant errors or exceptions found in the specified log files.")
        return 0

    sections = diagnose_entries(entries, model=args.model)
    full_report = (
        "# Diagnostic Summary Report — IBM WebSphere Application Server ND\n\n"
        f"**Model:** `{args.model}` | **Unique signatures analyzed:** {len(entries)}\n\n"
        + "\n\n---\n\n".join(sections)
    )

    if args.output:
        args.output.write_text(full_report, encoding="utf-8")
        print(f"Report saved to: {args.output}")
    else:
        print(full_report)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## 4. Usage Examples

### Analyze `SystemOut.log` Only

```bash
python3 -m venv mq_ai_env
python3 was_nd_log_analyzer.py --system-out /path/to/SystemOut.log
```

#### OutPut

```bash
# Diagnostic Summary Report — IBM WebSphere Application Server ND

**Model:** `qwen2.5-coder:0.5b` | **Unique signatures analyzed:** 13

### #1 — Signature `1c2e3369f01008c8` (Occurrences: 1 | Source: SystemOut.log)

Exception / Error to Diagnose:
TS 00000070 WorkQueueMana W TCPC0005W: TCP Channel sonOutputTcpConnectorOutputChannel_0 could not obtain thread from thread pool sonOutThreadPool.
12/14/26 1:36:37:609 CET
00000070 WorkQueueMana W TCPC0005W: TCP Channel sonOutputTcpConnectorOutputChannel_0 could not obtain thread from thread pool sonOutThreadPool.

Remediation Actions:
To resolve the issue, you need to ensure that the `sonOutThreadPool` is properly configured and running. Here are some steps you can take:

1. **Check Thread Pool Configuration**:
   - Verify that the number of threads in the `sonOutThreadPool` is sufficient for your application's needs.
   - Adjust the thread pool size if necessary.

2. **Review JVM Resources**:
   - Ensure that there are enough resources available to handle the load on the `sonOutThreadPool`.
   - Check for memory leaks or resource contention issues.

3. **Network Security**:
   - If you're using a network, ensure that the firewall rules allow traffic between the WAS and the application.
   - Verify that the network settings are correct and not blocking the necessary ports.

4. **Resource Management**:
   - Review any resources used by your application (e.g., database connections, file handles).
   - Ensure that these resources are properly managed to prevent resource exhaustion.

5. **Logging and Monitoring**:
   - Enable detailed logging for both the `sonOutThreadPool` and other relevant components.
   - Monitor the logs for any errors or warnings related to thread management or network issues.

By following these steps, you should be able to identify and resolve the issue causing the TCP Channel sonOutputTcpConnectorOutputChannel_0 not to obtain a thread from the `sonOutThreadPool`.

---
```

### Combined Analysis (`SystemOut.log` + `SystemErr.log`) with Report Export

```bash
python3 -m venv mq_ai_env
python3 was_nd_log_analyzer.py   --system-out /path/to/SystemOut.log   --system-err /path/to/SystemErr.log   --output report_was_nd.md
```

---

## 5. Verification Best Practices in WAS ND Environments

> [!TIP]
> **Documentation Cross-Check:** Because `qwen2.5-coder:0.5b` is a compact local model designed for rapid synthesis, always validate detected message codes (e.g., `SRVE`, `J2CA`, `WTRN`, `CWWSR`, `ADMN` prefixes) against the *Messages and codes* section of the official **IBM WebSphere Application Server Network Deployment** documentation.

> [!NOTE]
> **FFDC Correlation:** For complex exceptions or truncated stack traces, cross-reference the original event timestamp with the files in the `logs/ffdc/` directory of the application server profile or Deployment Manager (`dmgr`).

---

## 6. Third-Party Trademarks

IBM, WebSphere, and WebSphere Application Server are trademarks or registered trademarks of International Business Machines Corporation. Java and Jakarta are trademarks or registered trademarks of Oracle and/or the Eclipse Foundation. Python is a registered trademark of the Python Software Foundation. All other product names and trademarks mentioned in this guide belong to their respective owners. See [`NOTICE`](./NOTICE) for details.
