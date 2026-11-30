from pathlib import Path
import json


BASE_DIR = Path(__file__).resolve().parent.parent
HISTORY_FILE = BASE_DIR / "data" / "processed" / "alert_history.json"


def load_alert_history():
    """Load all recorded alerts."""

    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return []


def save_alert_history(history):
    """Save alert history."""

    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(HISTORY_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4)


def record_alert(alert):
    """Record a newly generated alert."""

    history = load_alert_history()

    history.append(alert)

    save_alert_history(history)

    return alert


def get_alert_history():
    """Return all recorded alerts."""

    return load_alert_history()


def get_machine_alert_history(unit_id):
    """Return alerts for one machine."""

    history = load_alert_history()

    return [
        alert
        for alert in history
        if int(alert["unit_id"]) == int(unit_id)
    ]


if __name__ == "__main__":

    test_alert = {
        "unit_id": 1,
        "cycle": 192,
        "predicted_rul": 4.86,
        "risk_level": "CRITICAL",
        "critical_streak": 16,
        "safety_action": "EMERGENCY_SHUTDOWN",
        "alert_type": "EMERGENCY",
        "message": (
            "Machine 1 has reached a persistent critical "
            "condition requiring EMERGENCY_SHUTDOWN."
        )
    }

    record_alert(test_alert)

    print("\n========== ALERT HISTORY TEST ==========")
    print(get_alert_history())