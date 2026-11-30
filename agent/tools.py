import pandas as pd
from pathlib import Path

from rag.retriever import retrieve


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

SAFETY_FILE = BASE_DIR / "data" / "processed" / "safety_predictions.csv"


# --------------------------------------------------
# LOAD SAFETY DATA
# --------------------------------------------------

def load_safety_data():

    if not SAFETY_FILE.exists():
        raise FileNotFoundError(
            f"Safety predictions not found: {SAFETY_FILE}"
        )

    return pd.read_csv(SAFETY_FILE)


# --------------------------------------------------
# TOOL 1: GET MACHINE STATUS
# --------------------------------------------------

def get_machine_status(unit_id):

    data = load_safety_data()

    machine_data = data[data["unit_id"] == unit_id]

    if machine_data.empty:
        return {
            "error": f"Machine {unit_id} was not found."
        }

    latest = machine_data.iloc[-1]

    return {
        "unit_id": int(latest["unit_id"]),
        "cycle": int(latest["cycle"]),
        "predicted_rul": float(latest["Predicted_RUL"]),
        "risk_level": str(latest["Risk_Level"]),
        "safety_action": str(latest["Safety_Action"]),
        "critical_streak": int(latest["Critical_Streak"])
    }


# --------------------------------------------------
# TOOL 2: GET RUL PREDICTION
# --------------------------------------------------

def get_rul_prediction(unit_id):

    status = get_machine_status(unit_id)

    if "error" in status:
        return status

    return {
        "unit_id": status["unit_id"],
        "cycle": status["cycle"],
        "predicted_rul": status["predicted_rul"]
    }


# --------------------------------------------------
# TOOL 3: CHECK SAFETY STATUS
# --------------------------------------------------

def check_safety_status(unit_id):

    status = get_machine_status(unit_id)

    if "error" in status:
        return status

    return {
        "unit_id": status["unit_id"],
        "risk_level": status["risk_level"],
        "safety_action": status["safety_action"],
        "critical_streak": status["critical_streak"]
    }


# --------------------------------------------------
# TOOL 4: SEARCH MAINTENANCE KNOWLEDGE
# --------------------------------------------------

def search_maintenance_knowledge(query):

    results = retrieve(query, top_k=3)

    return [
        {
            "score": result["score"],
            "knowledge": result["text"]
        }
        for result in results
    ]


# --------------------------------------------------
# TEST ALL TOOLS
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("STEP 24 - AGENT TOOLS TEST")
    print("=" * 60)

    # ----------------------------------------------
    # MACHINE STATUS
    # ----------------------------------------------

    print("\n[TOOL 1] MACHINE STATUS")

    status = get_machine_status(1)

    print(status)

    # ----------------------------------------------
    # RUL
    # ----------------------------------------------

    print("\n[TOOL 2] RUL PREDICTION")

    rul = get_rul_prediction(1)

    print(rul)

    # ----------------------------------------------
    # SAFETY
    # ----------------------------------------------

    print("\n[TOOL 3] SAFETY STATUS")

    safety = check_safety_status(1)

    print(safety)

    # ----------------------------------------------
    # RAG
    # ----------------------------------------------

    print("\n[TOOL 4] MAINTENANCE KNOWLEDGE")

    query = "What should be done when RUL is critically low?"

    knowledge = search_maintenance_knowledge(query)

    for i, item in enumerate(knowledge, start=1):

        print(f"\n--- Knowledge Result {i} ---")
        print("Score:", item["score"])
        print(item["knowledge"])

    print("\n" + "=" * 60)
    print("AGENT TOOLS TEST COMPLETED")
    print("=" * 60)