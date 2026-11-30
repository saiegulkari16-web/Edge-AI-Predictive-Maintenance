from agent.tools import (
    get_machine_status,
    check_safety_status,
    search_maintenance_knowledge
)


def make_decision(unit_id):

    # --------------------------------------------------
    # 1. GET MACHINE INFORMATION
    # --------------------------------------------------

    machine = get_machine_status(unit_id)

    if "error" in machine:
        return {
            "unit_id": unit_id,
            "decision": "ERROR",
            "reason": machine["error"]
        }

    # --------------------------------------------------
    # 2. GET SAFETY INFORMATION
    # --------------------------------------------------

    safety = check_safety_status(unit_id)

    if "error" in safety:
        return {
            "unit_id": unit_id,
            "decision": "ERROR",
            "reason": safety["error"]
        }

    # --------------------------------------------------
    # 3. SEARCH MAINTENANCE KNOWLEDGE
    # --------------------------------------------------

    query = (
        f"Maintenance action for {safety['risk_level']} "
        f"condition with RUL {machine['predicted_rul']} "
        f"and critical streak {safety['critical_streak']}"
    )

    knowledge = search_maintenance_knowledge(query)

    # --------------------------------------------------
    # 4. APPLY DETERMINISTIC SAFETY RULES
    # --------------------------------------------------

    risk_level = safety["risk_level"]
    safety_action = safety["safety_action"]
    critical_streak = safety["critical_streak"]
    rul = machine["predicted_rul"]

    if safety_action == "EMERGENCY_SHUTDOWN":

        decision = "EMERGENCY_ACTION_REQUIRED"

        reason = (
            f"Machine {unit_id} is in a persistent critical condition. "
            f"Predicted RUL is {rul:.2f} cycles and the critical streak "
            f"is {critical_streak}. The deterministic safety engine "
            f"has generated an emergency shutdown recommendation."
        )

        recommendation = (
            "Prioritize the safety-engine emergency action and "
            "immediate maintenance inspection. The AI agent must "
            "not override the deterministic safety decision."
        )

    elif risk_level == "CRITICAL":

        decision = "CRITICAL_MONITORING"

        reason = (
            f"Machine {unit_id} has a critical predicted RUL of "
            f"{rul:.2f} cycles, but the safety engine has not yet "
            f"triggered emergency action."
        )

        recommendation = (
            "Increase monitoring and investigate the machine condition. "
            "Continue checking whether the critical condition persists."
        )

    elif risk_level == "WARNING":

        decision = "MAINTENANCE_RECOMMENDED"

        reason = (
            f"Machine {unit_id} is in the warning range with "
            f"predicted RUL of {rul:.2f} cycles."
        )

        recommendation = (
            "Schedule a maintenance inspection and continue monitoring "
            "machine-condition trends."
        )

    else:

        decision = "NORMAL_OPERATION"

        reason = (
            f"Machine {unit_id} is currently classified as normal "
            f"with predicted RUL of {rul:.2f} cycles."
        )

        recommendation = (
            "Continue normal operation and monitor machine condition."
        )

    # --------------------------------------------------
    # 5. RETURN AGENT DECISION
    # --------------------------------------------------

    return {
        "unit_id": unit_id,
        "cycle": machine["cycle"],
        "predicted_rul": machine["predicted_rul"],
        "risk_level": risk_level,
        "critical_streak": critical_streak,
        "safety_action": safety_action,
        "decision": decision,
        "reason": reason,
        "recommendation": recommendation,
        "knowledge_results": knowledge
    }


# --------------------------------------------------
# TEST DECISION ENGINE
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("STEP 25 - AGENT DECISION ENGINE")
    print("=" * 60)

    unit_id = 1

    result = make_decision(unit_id)

    print("\n========== MACHINE STATUS ==========")

    print("Unit ID:", result["unit_id"])
    print("Cycle:", result["cycle"])
    print("Predicted RUL:", result["predicted_rul"])

    print("\n========== SAFETY STATUS ==========")

    print("Risk Level:", result["risk_level"])
    print("Critical Streak:", result["critical_streak"])
    print("Safety Action:", result["safety_action"])

    print("\n========== AGENT DECISION ==========")

    print("Decision:", result["decision"])

    print("\nReason:")
    print(result["reason"])

    print("\nRecommendation:")
    print(result["recommendation"])

    print("\n========== KNOWLEDGE USED ==========")

    for i, item in enumerate(result["knowledge_results"], start=1):

        print(f"\nKnowledge Result {i}")
        print("Match Score:", item["score"])
        print(item["knowledge"][:500])

    print("\n" + "=" * 60)
    print("AGENT DECISION ENGINE COMPLETED")
    print("=" * 60)