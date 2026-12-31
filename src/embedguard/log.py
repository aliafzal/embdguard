"""Structured JSONL logger for embedding stats and alerts."""
import json
import os


class JSONLLogger:
    """Append-only JSONL logger for stats and alerts.

    Each line is a JSON object with:
        {"type": "stats"|"alert", "step": int, "data": {...}}
    """

    def __init__(self, path: str):
        self._path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._file = open(path, "a")

    def log_stats(self, step: int, table_stats: dict) -> None:
        for table_name, stats in table_stats.items():
            # Filter out non-serializable fields
            clean = {}
            for k, v in stats.items():
                if k in ("accessed_ids", "row_counts"):
                    continue  # skip large lists in stats log
                clean[k] = v
            line = json.dumps({
                "type": "stats",
                "step": step,
                "table": table_name,
                "data": clean,
            })
            self._file.write(line + "\n")

    def log_alert(self, alert) -> None:
        line = json.dumps({"type": "alert", **alert.to_dict()})
        self._file.write(line + "\n")

    def flush(self) -> None:
        self._file.flush()

    def close(self) -> None:
        self._file.close()
