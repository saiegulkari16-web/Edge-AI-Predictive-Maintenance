from pathlib import Path
import json

from notification.alert_history import record_alert


# Store notification state separately from the existing project data.
BASE_DIR = Path(__file__).resolve().parent.parent
STATE_FILE = BASE_DIR / "data" / "processed" / "notification_state.json"


def load_notification_state():
    """
    Load previously recorded notification states.
    """
    if not STATE_FILE.exists():
        return {}

    try:
        with open(STATE_FILE, "r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return {}


def save_notification_state(state):
    """
    Save notification states.
    """
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(STATE_FILE, "w", encoding="utf-8") as file:
        json.dump(state, file, indent=4)


def determine_alert_type(risk_level, safety_action):
    """
    Convert the deterministic Safety Engine result
    into a notification type.
    """

    if safety_action == "EMERGENCY_SHUTDOWN":
        return "EMERGENCY"

    if risk_level == "CRITICAL":
        return "CRITICAL"

    if risk_level == "WARNING":
        return "WARNING"

    return None


def create_alert(
    unit_id,
    cycle,
    predicted_rul,
    risk_level,
    safety_action,
    critical_streak
):
    """
    Create a notification event based on the Safety Engine result.

    Returns:
        alert dictionary if a new alert should be generated.
        None if no notification is required.
    """

    alert_type = determine_alert_type(
        risk_level,
        safety_action
    )

    # ---------------------------------------------------------
    # NORMAL CONDITION
    # ---------------------------------------------------------
    # No notification is required.
    #
    # Important:
    # Clear the previous alert state so that if the machine
    # later becomes WARNING / CRITICAL / EMERGENCY, it can
    # generate a new notification.
    # ---------------------------------------------------------

    if alert_type is None:

        state = load_notification_state()

        machine_key = str(unit_id)

        if machine_key in state:
            del state[machine_key]
            save_notification_state(state)

        return None

    # ---------------------------------------------------------
    # LOAD PREVIOUS NOTIFICATION STATE
    # ---------------------------------------------------------

    state = load_notification_state()

    machine_key = str(unit_id)

    previous_alert = state.get(machine_key)

    # ---------------------------------------------------------
    # AVOID REPEATED NOTIFICATIONS
    # ---------------------------------------------------------

    if previous_alert == alert_type:
        return None

    # ---------------------------------------------------------
    # RECORD NEW ALERT STATE
    # ---------------------------------------------------------

    state[machine_key] = alert_type

    save_notification_state(state)

    # ---------------------------------------------------------
    # CREATE MESSAGE
    # ---------------------------------------------------------

    if alert_type == "WARNING":

        message = (
            f"Machine {unit_id} has entered WARNING condition. "
            f"Predicted RUL is {predicted_rul:.2f} cycles. "
            "Maintenance inspection is recommended."
        )

    elif alert_type == "CRITICAL":

        message = (
            f"Machine {unit_id} has entered CRITICAL condition. "
            f"Predicted RUL is {predicted_rul:.2f} cycles. "
            "Immediate maintenance inspection is recommended."
        )

    else:

        message = (
            f"Machine {unit_id} has reached a persistent critical "
            f"condition requiring EMERGENCY_SHUTDOWN. "
            f"Predicted RUL is {predicted_rul:.2f} cycles."
        )

    # ---------------------------------------------------------
    # CREATE ALERT DICTIONARY
    # ---------------------------------------------------------

    alert = {
        "unit_id": int(unit_id),
        "cycle": int(cycle),
        "predicted_rul": round(float(predicted_rul), 2),
        "risk_level": str(risk_level),
        "critical_streak": int(critical_streak),
        "safety_action": str(safety_action),
        "alert_type": alert_type,
        "message": message
    }

    # ---------------------------------------------------------
    # SAVE ALERT TO ALERT HISTORY
    # ---------------------------------------------------------

    record_alert(alert)

    return alert


# =============================================================
# TEST NOTIFICATION ESCALATION
# =============================================================

if __name__ == "__main__":

    print("\n========== NOTIFICATION ESCALATION TEST ==========")

    # ---------------------------------------------------------
    # WARNING TEST
    # ---------------------------------------------------------

    alert = create_alert(
        unit_id=1,
        cycle=170,
        predicted_rul=33.79,
        risk_level="WARNING",
        safety_action="MAINTENANCE_ALERT",
        critical_streak=0
    )

    print("\nWARNING:")
    print(alert)

    # ---------------------------------------------------------
    # CRITICAL TEST
    # ---------------------------------------------------------

    alert = create_alert(
        unit_id=1,
        cycle=185,
        predicted_rul=15.00,
        risk_level="CRITICAL",
        safety_action="CRITICAL_MONITORING",
        critical_streak=1
    )

    print("\nCRITICAL:")
    print(alert)

    # ---------------------------------------------------------
    # EMERGENCY TEST
    # ---------------------------------------------------------

    alert = create_alert(
        unit_id=1,
        cycle=192,
        predicted_rul=4.86,
        risk_level="CRITICAL",
        safety_action="EMERGENCY_SHUTDOWN",
        critical_streak=16
    )

    print("\nEMERGENCY:")
    print(alert)