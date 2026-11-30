import json
from pathlib import Path


# --------------------------------------------------
# PATH TO KNOWLEDGE BASE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_PATH = BASE_DIR / "knowledge_base" / "knowledge_base.json"


# --------------------------------------------------
# LOAD KNOWLEDGE BASE
# --------------------------------------------------

def load_knowledge_base():
    if not KNOWLEDGE_BASE_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge base not found: {KNOWLEDGE_BASE_PATH}"
        )

    with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as file:
        knowledge = json.load(file)

    return knowledge


# --------------------------------------------------
# SIMPLE KEYWORD RETRIEVER
# --------------------------------------------------

def retrieve(query, top_k=3):

    knowledge = load_knowledge_base()

    query_words = set(query.lower().split())

    results = []

    for item in knowledge:

        # Support common JSON structures
        if isinstance(item, dict):
            text = " ".join(str(value) for value in item.values())
        else:
            text = str(item)

        text_lower = text.lower()

        # Count matching query words
        score = sum(
            1 for word in query_words
            if len(word) > 2 and word in text_lower
        )

        if score > 0:
            results.append({
                "score": score,
                "text": text
            })

    # Highest matching score first
    results.sort(
        key=lambda x: x["score"],
        reverse=True
    )

    return results[:top_k]


# --------------------------------------------------
# TEST RETRIEVER
# --------------------------------------------------

if __name__ == "__main__":

    print("=" * 50)
    print("RAG RETRIEVER TEST")
    print("=" * 50)

    query = "What should be done when RUL is critically low?"

    print("\nQuery:")
    print(query)

    results = retrieve(query)

    print("\nRetrieved knowledge:")

    if not results:
        print("No relevant knowledge found.")

    else:
        for i, result in enumerate(results, start=1):

            print(f"\n--- Result {i} ---")
            print(f"Match score: {result['score']}")
            print(result["text"])

    print("\n" + "=" * 50)
    print("RETRIEVER TEST COMPLETED")
    print("=" * 50)