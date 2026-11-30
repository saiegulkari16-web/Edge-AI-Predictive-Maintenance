import os
import smtplib
from email.message import EmailMessage
from dotenv import load_dotenv


# Load variables from .env
load_dotenv()


SMTP_SERVER = os.getenv("SMTP_SERVER")
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME")
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD")

ALERT_RECIPIENTS = [
    email.strip()
    for email in os.getenv("ALERT_RECIPIENTS", "").split(",")
    if email.strip()
]


def send_email_alert(alert):
    """
    Send a maintenance notification email
    to all configured recipients.
    """

    if not SMTP_USERNAME:
        raise ValueError("SMTP_USERNAME is not configured.")

    if not SMTP_PASSWORD:
        raise ValueError("SMTP_PASSWORD is not configured.")

    if not ALERT_RECIPIENTS:
        raise ValueError("ALERT_RECIPIENTS is not configured.")

    alert_type = alert["alert_type"]
    unit_id = alert["unit_id"]

    if alert_type == "WARNING":
        subject = f"🟡 EDGE AI - Maintenance Warning - Machine {unit_id}"

    elif alert_type == "CRITICAL":
        subject = f"🔴 EDGE AI - Critical Maintenance Alert - Machine {unit_id}"

    elif alert_type == "EMERGENCY":
        subject = f"🚨 EDGE AI - Emergency Safety Alert - Machine {unit_id}"

    else:
        subject = f"EDGE AI - Maintenance Alert - Machine {unit_id}"

    body = f"""
EDGE AI PREDICTIVE MAINTENANCE SYSTEM

Machine ID: {alert["unit_id"]}
Cycle: {alert["cycle"]}

Predicted RUL: {alert["predicted_rul"]} cycles
Risk Level: {alert["risk_level"]}
Critical Streak: {alert["critical_streak"]}
Safety Action: {alert["safety_action"]}

ALERT TYPE:
{alert["alert_type"]}

MESSAGE:
{alert["message"]}

IMPORTANT SAFETY INFORMATION:
The deterministic Safety Engine has priority over
the AI assistant.

The AI assistant must not override the
deterministic safety decision.

This notification represents a software-level
maintenance/safety recommendation.

--
Edge AI Predictive Maintenance System
"""

    message = EmailMessage()
    message["From"] = SMTP_USERNAME
    message["To"] = ", ".join(ALERT_RECIPIENTS)
    message["Subject"] = subject
    message.set_content(body)

    with smtplib.SMTP(SMTP_SERVER, SMTP_PORT) as server:
        server.starttls()
        server.login(SMTP_USERNAME, SMTP_PASSWORD)
        server.send_message(message)

    return {
        "success": True,
        "recipients": ALERT_RECIPIENTS,
        "subject": subject
    }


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

    print("\n========== EMAIL TEST ==========")

    result = send_email_alert(test_alert)

    print("Email sent successfully!")
    print("Recipients:", result["recipients"])
    print("Subject:", result["subject"])