from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

documents = [
    "Students must maintain the required attendance percentage.",
    "Students can apply for leave through the university portal.",
    "Examination eligibility depends on university regulations."
]

model = SentenceTransformer("all-MiniLM-L6-v2")

# (i) embeddings for the documents as a NumPy array
document_embeddings = np.array(model.encode(documents)).astype("float32")

# (ii) create the FAISS index and add the document embeddings (1,384)
dimension = document_embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(document_embeddings)

# (iii) query embedding and similarity search (top 1 result)
query = "How can I apply for leave?"
query_embedding = np.array(model.encode([query])).astype("float32")
distances, indices = index.search(query_embedding, 1)

retrieved_context = documents[indices[0][0]]
print("Retrieved Context:", retrieved_context)
print("Distance:", distances[0][0])

# (iv) context-based prompt for the LLM
prompt = f"""Answer the question using only the context below.

Question: {query}

Rag Retrieved Context: {retrieved_context}

print("\n--- Prompt for LLM ---")
print(prompt)