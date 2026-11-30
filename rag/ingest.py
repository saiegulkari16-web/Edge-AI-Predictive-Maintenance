import os
import json


# ============================================================
# CONFIGURATION
# ============================================================

DOCUMENTS_FOLDER = "rag/documents"

OUTPUT_FOLDER = "rag/knowledge_base"

OUTPUT_FILE = "rag/knowledge_base/knowledge_base.json"


# ============================================================
# CREATE OUTPUT FOLDER
# ============================================================

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ============================================================
# LOAD DOCUMENTS
# ============================================================

print("\n==========================================")
print("STEP 23B - RAG INGESTION")
print("==========================================")

print("\n========== LOADING DOCUMENTS ==========")

documents = []

for filename in sorted(os.listdir(DOCUMENTS_FOLDER)):

    if filename.endswith(".txt"):

        file_path = os.path.join(
            DOCUMENTS_FOLDER,
            filename
        )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            text = file.read().strip()

        document = {
            "id": len(documents) + 1,
            "filename": filename,
            "text": text
        }

        documents.append(document)

        print(
            "Loaded:",
            filename
        )


# ============================================================
# VALIDATE DOCUMENTS
# ============================================================

print("\n========== DOCUMENT SUMMARY ==========")

print(
    "Number of documents:",
    len(documents)
)

for document in documents:

    print(
        f"{document['id']}. "
        f"{document['filename']} "
        f"({len(document['text'])} characters)"
    )


# ============================================================
# SAVE KNOWLEDGE BASE
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        documents,
        file,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# COMPLETION
# ============================================================

print("\nKnowledge base created successfully.")

print("\nSaved to:")

print(OUTPUT_FILE)

print("\n==========================================")
print("RAG INGESTION COMPLETED")
print("==========================================")