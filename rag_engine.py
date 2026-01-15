# import faiss, numpy as np
# from groq import Groq
# from config import *

# client = Groq(api_key=GROQ_API_KEY)

# def answer_query(query, chunks, top_k):
#     index = faiss.read_index(FAISS_INDEX_PATH)
#     q_emb = client.embeddings.create(model=EMBEDDING_MODEL, input=query).data[0].embedding
#     _, I = index.search(np.array([q_emb]).astype("float32"), top_k)
#     context = [chunks[i] for i in I[0]]
#     prompt = f"Context:\n{' '.join(context)}\n\nQuestion:{query}"
#     response = client.chat.completions.create(model=LLM_MODEL, messages=[{"role":"user","content":prompt}])
#     return response.choices[0].message.content, context


import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from groq import Groq
from config import *

embedder = SentenceTransformer(EMBEDDING_MODEL)
client = Groq(api_key=GROQ_API_KEY)

def answer_query(query, chunks, top_k):
    index = faiss.read_index(FAISS_INDEX_PATH)

    query_embedding = embedder.encode([query])

    _, I = index.search(
        np.array(query_embedding).astype("float32"),
        top_k
    )

    retrieved_chunks = [chunks[i] for i in I[0]]
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
Answer the question using ONLY the context below.

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}]
    )

    return response.choices[0].message.content, retrieved_chunks
