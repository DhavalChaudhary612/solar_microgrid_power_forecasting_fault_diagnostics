"""
Diagnostic Run History Manager.
Persists past diagnostic sessions to disk so results survive browser/server restarts.
"""
import os
import json
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd

from src.config import STATE_NORMAL, STATE_WEATHER_DROP, STATE_HARDWARE_FAULT


def get_history_dir() -> Path:
    base_dir = Path(__file__).resolve().parent.parent
    hist_dir = base_dir / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    return hist_dir


def get_index_path() -> Path:
    return get_history_dir() / "history_index.json"


def load_history_index() -> List[Dict[str, Any]]:
    idx_path = get_index_path()
    if not idx_path.exists():
        return []
    try:
        with open(idx_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def save_history_index(records: List[Dict[str, Any]]):
    idx_path = get_index_path()
    try:
        with open(idx_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
    except Exception as e:
        print(f"Error saving history index: {e}")


def save_diagnostic_run(source_name: str, df_diagnosed: pd.DataFrame) -> Dict[str, Any]:
    """
    Saves a diagnosed dataset and its metadata summary to persistent disk storage.
    """
    hist_dir = get_history_dir()
    run_id = f"RUN_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    timestamp_str = datetime.now().strftime("%d %b %Y, %I:%M %p")

    total_records = len(df_diagnosed)
    normal_count = int((df_diagnosed['diagnostic_state'] == STATE_NORMAL).sum()) if 'diagnostic_state' in df_diagnosed.columns else 0
    weather_count = int((df_diagnosed['diagnostic_state'] == STATE_WEATHER_DROP).sum()) if 'diagnostic_state' in df_diagnosed.columns else 0
    fault_count = int((df_diagnosed['diagnostic_state'] == STATE_HARDWARE_FAULT).sum()) if 'diagnostic_state' in df_diagnosed.columns else 0

    health_score = round((normal_count / max(1, total_records)) * 100, 1)

    # Sub-fault breakdown
    sub_faults = {}
    if 'fault_type' in df_diagnosed.columns:
        counts = df_diagnosed[df_diagnosed['diagnostic_state'] == STATE_HARDWARE_FAULT]['fault_type'].value_counts()
        sub_faults = {k: int(v) for k, v in counts.items()}

    # Save full CSV
    csv_filename = f"{run_id}.csv"
    csv_path = hist_dir / csv_filename
    df_diagnosed.to_csv(csv_path, index=False)

    record = {
        "run_id": run_id,
        "timestamp": timestamp_str,
        "source_name": source_name,
        "total_records": total_records,
        "health_score": health_score,
        "normal_count": normal_count,
        "weather_count": weather_count,
        "fault_count": fault_count,
        "sub_faults": sub_faults,
        "csv_filename": csv_filename
    }

    # Prepend to index (newest first)
    records = load_history_index()
    records.insert(0, record)
    save_history_index(records)

    return record


def load_diagnostic_run(run_id: str) -> Optional[pd.DataFrame]:
    """
    Loads full diagnosed DataFrame from history by run_id.
    """
    hist_dir = get_history_dir()
    csv_path = hist_dir / f"{run_id}.csv"
    if not csv_path.exists():
        return None
    try:
        return pd.read_csv(csv_path)
    except Exception as e:
        print(f"Error reading history CSV {csv_path}: {e}")
        return None


def delete_diagnostic_run(run_id: str):
    """
    Deletes a specific history record and its CSV file.
    """
    hist_dir = get_history_dir()
    csv_path = hist_dir / f"{run_id}.csv"
    if csv_path.exists():
        try:
            csv_path.unlink()
        except Exception:
            pass

    records = load_history_index()
    records = [r for r in records if r.get("run_id") != run_id]
    save_history_index(records)


def clear_all_history():
    """
    Wipes all saved history runs.
    """
    hist_dir = get_history_dir()
    for f in hist_dir.glob("RUN_*.csv"):
        try:
            f.unlink()
        except Exception:
            pass
    save_history_index([])
