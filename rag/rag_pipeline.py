from retriever import retrieve


def answer_query(query):

    results = retrieve(query, top_k=3)

    if not results:
        return {
            "query": query,
            "answer": "No relevant maintenance knowledge was found.",
            "sources": []
        }

    # Combine retrieved knowledge
    knowledge = []

    for result in results:
        knowledge.append(result["text"])

    answer = "\n\n".join(knowledge)

    return {
        "query": query,
        "answer": answer,
        "sources": results
    }


if __name__ == "__main__":

    print("=" * 55)
    print("RAG PIPELINE TEST")
    print("=" * 55)

    query = "What should we do if the machine has a persistent critical RUL?"

    result = answer_query(query)

    print("\nQUERY:")
    print(result["query"])

    print("\nRETRIEVED MAINTENANCE KNOWLEDGE:")
    print(result["answer"])

    print("\n" + "=" * 55)
    print("RAG PIPELINE TEST COMPLETED")
    print("=" * 55)