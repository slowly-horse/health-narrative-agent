"""Pretty-print a JSONL log file.

Run:
    venv/bin/python scripts/pretty_jsonl.py logs/agent_proxy.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path
import sys


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: venv/bin/python scripts/pretty_jsonl.py <path-to-jsonl>")
        raise SystemExit(1)

    log_path = Path(sys.argv[1])

    for line_number, line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue

        print(f"\n--- event line {line_number} ---")
        try:
            parsed = json.loads(line)
            print(json.dumps(parsed, indent=2, ensure_ascii=False))
        except json.JSONDecodeError:
            print(line)


if __name__ == "__main__":
    main()
