import chromadb
import ollama
from pypdf import PdfReader
import streamlit as st

st.title("Local Vector-DB RAG Assistant")
client = chromadb.PersistentClient(path="./chroma_db")
col = client.get_or_create_collection(name="pdf_docs")

uploaded_file = st.file_uploader("1. Upload PDF", type="pdf")
if uploaded_file and st.button("Index PDF"):
  reader = PdfReader(uploaded_file)
  with st.spinner("Indexing..."):
    for i, page in enumerate(reader.pages):
      text = page.extract_text() or ""
      if text.strip():
        emb = ollama.embeddings(model="nomic-embed-text", prompt=text)[
            "embedding"
        ]
        col.upsert(
            ids=[f"{uploaded_file.name}_p{i+1}"],
            embeddings=[emb],
            documents=[text],
            metadatas=[{"page": i + 1}],
        )
  st.success(f"Indexed {len(reader.pages)} pages!")

query = st.text_input("2. Ask a question (press Enter):")
if query:
  q_emb = ollama.embeddings(model="nomic-embed-text", prompt=query)["embedding"]
  res = col.query(query_embeddings=[q_emb], n_results=2)
  if res["documents"] and res["documents"][0]:
    context = "\n\n".join(res["documents"][0])
    pages = [m["page"] for m in res["metadatas"][0]]
    with st.spinner("Thinking..."):
      ans = ollama.chat(
          model="llama3.2",
          messages=[{
              "role": "user",
              "content": f"Context:\n{context}\n\nQuestion: {query}",
          }],
      )
    st.write(ans["message"]["content"])
    st.info(f"Sources: Page(s) {pages}")
