import ollama

from agent.tools import (
    get_machine_status,
    check_safety_status,
    search_maintenance_knowledge
)


MODEL = "llama3.2:3b"


def run_agent(unit_id):

    print("=" * 60)
    print("STEP 26 - AGENTIC AI")
    print("=" * 60)

    # --------------------------------------------------
    # 1. MACHINE STATUS
    # --------------------------------------------------

    machine = get_machine_status(unit_id)

    if "error" in machine:
        return {
            "unit_id": unit_id,
            "error": machine["error"]
        }

    print("\n========== MACHINE STATUS ==========")
    print(machine)

    # --------------------------------------------------
    # 2. SAFETY STATUS
    # --------------------------------------------------

    safety = check_safety_status(unit_id)

    if "error" in safety:
        return {
            "unit_id": unit_id,
            "error": safety["error"]
        }

    print("\n========== SAFETY STATUS ==========")
    print(safety)

    # --------------------------------------------------
    # 3. RAG RETRIEVAL
    # --------------------------------------------------

    query = (
        "What action should be taken when predicted RUL "
        "is critically low and the critical condition persists?"
    )

    knowledge = search_maintenance_knowledge(query)

    print("\n========== RAG KNOWLEDGE ==========")

    knowledge_text = ""

    for item in knowledge[:2]:

        text = item.get("knowledge", "")

        knowledge_text += text[:800] + "\n"

    print(knowledge_text)

    # --------------------------------------------------
    # 4. SMALL PROMPT FOR LOCAL LLAMA
    # --------------------------------------------------

    prompt = f"""
You are an AI assistant for predictive maintenance.

IMPORTANT:
The deterministic safety engine has priority.
You must NEVER override its safety action.

Machine:
Unit: {machine['unit_id']}
Cycle: {machine['cycle']}
Predicted RUL: {machine['predicted_rul']}

Safety:
Risk: {safety['risk_level']}
Action: {safety['safety_action']}
Critical streak: {safety['critical_streak']}

Relevant maintenance knowledge:
{knowledge_text}

Give a short response with exactly these three sections.

CONDITION:
Explain the machine condition using the provided RUL and risk level.

RECOMMENDATION:
Explain the maintenance response that is appropriate for the
provided risk level and safety action.

If the safety action is EMERGENCY_SHUTDOWN, explicitly state that
the condition is persistent critical and that immediate maintenance
inspection is required. Do NOT describe this condition as WARNING
or recommend only a warning-level maintenance alert.

SAFETY PRIORITY:
State that the deterministic safety engine has priority and that
the AI agent must not override its safety action.

Do not invent a different safety action.
Keep the response under 100 words.
"""

    # --------------------------------------------------
    # 5. LLAMA
    # --------------------------------------------------

    print("\n========== LLAMA AGENT REASONING ==========")

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response["message"]["content"]

    # --------------------------------------------------
    # SAFETY GUARD
    # --------------------------------------------------

    if safety["safety_action"] == "EMERGENCY_SHUTDOWN":

        if (
            "EMERGENCY_SHUTDOWN" not in answer
            and "emergency shutdown" not in answer.lower()
        ):
            answer = (
                "CONDITION:\n"
                f"The machine is in persistent critical condition "
                f"with predicted RUL {machine['predicted_rul']:.2f} cycles.\n\n"
                "RECOMMENDATION:\n"
                "Immediate maintenance inspection is required and "
                "the software-level emergency shutdown action must "
                "be followed.\n\n"
                "SAFETY PRIORITY:\n"
                "The deterministic safety engine has priority. "
                "The AI agent must not override its safety action."
            )

    print(answer)

    # --------------------------------------------------
    # 6. FINAL RESULT
    # --------------------------------------------------

    print("\n========== FINAL AGENT RESULT ==========")

    print("Safety Action:", safety["safety_action"])
    print("Agent Recommendation Generated: YES")

    print("\n" + "=" * 60)
    print("STEP 26 AGENTIC AI COMPLETED")
    print("=" * 60)

    return {
        "unit_id": unit_id,
        "cycle": machine["cycle"],
        "predicted_rul": machine["predicted_rul"],
        "risk_level": safety["risk_level"],
        "safety_action": safety["safety_action"],
        "critical_streak": safety["critical_streak"],
        "agent_response": answer
    }


# --------------------------------------------------
# CHATBOT FUNCTION
# --------------------------------------------------

def generate_chat_response(
    unit_id,
    question,
    conversation_history=None
):

    # --------------------------------------------------
    # 1. MACHINE STATUS
    # --------------------------------------------------

    machine = get_machine_status(unit_id)

    if "error" in machine:
        return f"Unable to retrieve machine status: {machine['error']}"

    # --------------------------------------------------
    # 2. SAFETY STATUS
    # --------------------------------------------------

    safety = check_safety_status(unit_id)

    if "error" in safety:
        return f"Unable to retrieve safety status: {safety['error']}"

    # --------------------------------------------------
    # 3. RAG KNOWLEDGE
    # --------------------------------------------------

    knowledge = search_maintenance_knowledge(question)

    knowledge_text = ""

    for item in knowledge[:3]:

        text = item.get(
            "knowledge",
            item.get("text", "")
        )

        knowledge_text += text[:700] + "\n"

    # --------------------------------------------------
    # 4. BUILD CONVERSATION HISTORY
    # --------------------------------------------------

    conversation_text = ""

    if conversation_history:

        for message in conversation_history[-6:]:

            role = message.get("role", "user")
            content = message.get("content", "")

            conversation_text += (
                f"{role.upper()}: {content}\n"
            )

    # --------------------------------------------------
    # 5. CHATBOT PROMPT
    # --------------------------------------------------

    prompt = f"""
You are Edge AI, a predictive maintenance
decision-support assistant.

IMPORTANT SAFETY RULE:
The deterministic safety engine has priority.
You must NEVER override or change its safety action.

CURRENT MACHINE:
Machine ID: {machine['unit_id']}
Cycle: {machine['cycle']}
Predicted RUL: {machine['predicted_rul']}

CURRENT SAFETY STATUS:
Risk Level: {safety['risk_level']}
Safety Action: {safety['safety_action']}
Critical Streak: {safety['critical_streak']}

RELEVANT MAINTENANCE KNOWLEDGE:
{knowledge_text}

PREVIOUS CONVERSATION:
{conversation_text}

USER QUESTION:
{question}

INSTRUCTIONS:

1. Answer the user's question directly.

2. Use the machine status, safety status,
   previous conversation, and maintenance knowledge.

3. Do not invent machine values or safety actions.

4. If the machine is CRITICAL, clearly state
   that it is critical.Use the deterministic safety thresholds exactly. 
   CRITICAL means predicted RUL <= 20 cycles. Do not introduce any different critical threshold.

5. If the safety action is EMERGENCY_SHUTDOWN,
   explicitly respect that safety action.

6. Never tell the user to ignore, bypass, or
   override the deterministic safety engine.

7. The AI is decision support only and does not
   directly control physical machinery.

8. If the safety action is EMERGENCY_SHUTDOWN, do not
   recommend continuing operation or waiting until the
   critical condition is reached. State that the machine
   should be handled according to the emergency shutdown
   procedure and inspected by qualified maintenance personnel.

9. Keep the answer concise and under 120 words.
"""

    # --------------------------------------------------
    # 6. ASK LOCAL LLAMA
    # --------------------------------------------------

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response["message"]["content"]

    # --------------------------------------------------
    # 7. SAFETY GUARD
    # --------------------------------------------------

    if safety["safety_action"] == "EMERGENCY_SHUTDOWN":

        if (
            "emergency shutdown" not in answer.lower()
            and "emergency_shutdown" not in answer.lower()
        ):

            answer += (
                "\n\nSafety note: The deterministic safety "
                "engine has identified EMERGENCY_SHUTDOWN. "
                "The AI assistant cannot override this "
                "safety action."
            )

    elif safety["risk_level"] == "CRITICAL":

        if "critical" not in answer.lower():

            answer += (
                "\n\nSafety note: The machine is currently "
                "in a CRITICAL condition according to the "
                "deterministic safety engine."
            )

    return answer


# --------------------------------------------------
# TEST AGENT
# --------------------------------------------------

if __name__ == "__main__":

    result = run_agent(unit_id=1)

    print("\n========== RETURNED AGENT RESULT ==========")
    print(result)