# import faiss, numpy as np
# from groq import Groq
# from utils import load_document, chunk_text
# from config import *

# client = Groq(api_key=GROQ_API_KEY)

# def build_faiss_index(file_paths):
#     chunks = []
#     for path in file_paths:
#         text = load_document(path)
#         chunks.extend(chunk_text(text))

#     embeddings = [client.embeddings.create(model=EMBEDDING_MODEL, input=c).data[0].embedding for c in chunks]

#     index = faiss.IndexFlatL2(len(embeddings[0]))
#     index.add(np.array(embeddings).astype("float32"))
#     faiss.write_index(index, FAISS_INDEX_PATH)
#     return chunks


import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from utils import load_document, chunk_text
from config import *

embedder = SentenceTransformer(EMBEDDING_MODEL)

def build_faiss_index(file_paths):
    chunks = []

    for path in file_paths:
        text = load_document(path)
        chunks.extend(chunk_text(text))

    embeddings = embedder.encode(chunks, show_progress_bar=True)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings).astype("float32"))

    faiss.write_index(index, FAISS_INDEX_PATH)
    return chunks
