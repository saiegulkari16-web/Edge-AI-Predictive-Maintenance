from fastapi import APIRouter
from pydantic import BaseModel
from notification.notification_engine import create_alert
from notification.email_sender import send_email_alert
from notification.alert_history import (
    get_alert_history,
    get_machine_alert_history
)

from ml.predict import predict_latest_rul, predict_rul_trend, predict_cycle_rul
from safety.safety_engine import check_safety, get_latest_safety_status
from rag.retriever import retrieve
from agent.decision import make_decision
from agent.agentic_ai import run_agent
router = APIRouter()

class ChatRequest(BaseModel):
    question: str
    conversation_history: list = []
@router.get("/machine/{unit_id}")
def get_machine_status(unit_id: int):

    # --------------------------------------------------------
    # STEP 1: Predict latest RUL
    # --------------------------------------------------------

    prediction = predict_latest_rul(unit_id)

    # --------------------------------------------------------
    # STEP 2: Get real Safety Engine status
    # --------------------------------------------------------

    safety_status = get_latest_safety_status(unit_id)

    # --------------------------------------------------------
    # STEP 3: Return combined result
    # --------------------------------------------------------

    return {
        "unit_id": prediction["unit_id"],
        "cycle": prediction["cycle"],
        "predicted_rul": round(
            prediction["predicted_rul"], 2
        ),
        "risk_level": safety_status["risk_level"],
        "critical_streak": safety_status["critical_streak"],
        "safety_action": safety_status["safety_action"]
    }

@router.get("/machine/{unit_id}/maintenance")
def get_maintenance_guidance(unit_id: int):

    prediction = predict_latest_rul(unit_id)

    query = (
        f"Maintenance guidance for machine {unit_id} "
        f"with predicted RUL {prediction['predicted_rul']}"
    )

    results = retrieve(query, top_k=3)

    return {
        "unit_id": unit_id,
        "predicted_rul": round(
            prediction["predicted_rul"], 2
        ),
        "maintenance_knowledge": results
    }

@router.get("/machine/{unit_id}/decision")
def get_agent_decision(unit_id: int):

    result = make_decision(unit_id)

    return result

@router.get("/machine/{unit_id}/agent")
def get_agent_response(unit_id: int):

    result = run_agent(unit_id)

    return result

@router.get("/machine/{unit_id}/trend")
def get_machine_trend(unit_id: int):
    trend = predict_rul_trend(unit_id)

    return {
        "unit_id": unit_id,
        "trend": trend.to_dict(orient="records")
    }
@router.get("/machine/{unit_id}/cycle/{cycle}")
def get_machine_cycle(unit_id: int, cycle: int):
    prediction = predict_cycle_rul(unit_id, cycle)

    return {
        "unit_id": prediction["unit_id"],
        "cycle": prediction["cycle"],
        "predicted_rul": round(
            prediction["predicted_rul"], 2
        )
    }
@router.post("/machine/{unit_id}/send-alert")
def send_machine_alert(unit_id: int):
    """
    Generate and send a notification based on
    the deterministic Safety Engine status.
    """

    safety_status = get_latest_safety_status(unit_id)
    prediction = predict_latest_rul(unit_id)

    alert = create_alert(
        unit_id=unit_id,
        cycle=prediction["cycle"],
        predicted_rul=prediction["predicted_rul"],
        risk_level=safety_status["risk_level"],
        safety_action=safety_status["safety_action"],
        critical_streak=safety_status["critical_streak"]
    )

    # No new alert required because of deduplication.
    if alert is None:
        return {
            "success": True,
            "notification_sent": False,
            "message": "No new notification required."
        }

    email_result = send_email_alert(alert)

    return {
        "success": True,
        "notification_sent": True,
        "alert": alert,
        "email": email_result
    }
@router.get("/alerts")
def get_all_alerts():
    """
    Return all recorded notification alerts.
    """
    return {
        "alerts": get_alert_history()
    }


@router.get("/machine/{unit_id}/alerts")
def get_machine_alerts(unit_id: int):
    """
    Return notification history for one machine.
    """
    return {
        "unit_id": unit_id,
        "alerts": get_machine_alert_history(unit_id)
    }
@router.post("/machine/{unit_id}/chat")
def chat_with_machine(unit_id: int, request: ChatRequest):

    question = request.question.strip()

    if not question:
        return {
            "success": False,
            "answer": "Please enter a question."
        }

    try:
        from agent.agentic_ai import generate_chat_response

        answer = generate_chat_response(
            unit_id=unit_id,
            question=question
        )

        return {
            "success": True,
            "unit_id": unit_id,
            "question": question,
            "answer": answer
        }

    except Exception as e:

        return {
            "success": False,
            "answer": f"Unable to generate AI response: {str(e)}"
        }
# --------------------------------------------------
# EDGE AI CHATBOT
# --------------------------------------------------

@router.post("/machine/{unit_id}/chat")
def chat_with_machine(unit_id: int, request: ChatRequest):

    question = request.question.strip()

    if not question:
        return {
            "success": False,
            "answer": "Please enter a question."
        }

    try:

        from agent.agentic_ai import generate_chat_response

        answer = generate_chat_response(
    unit_id=unit_id,
    question=question,
    conversation_history=request.conversation_history
)

        return {
            "success": True,
            "unit_id": unit_id,
            "question": question,
            "answer": answer
        }

    except Exception as e:

        return {
            "success": False,
            "answer": f"Unable to generate AI response: {str(e)}"
        }