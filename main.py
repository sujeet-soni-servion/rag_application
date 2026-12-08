from fastapi import FastAPI, File, UploadFile
import chromadb
from pypdf import PdfReader
import uuid
import os

from openai import OpenAI

app = FastAPI()

UPLOAD_DIR="upload"
os.makedirs(UPLOAD_DIR, exist_ok=True)

chroma_client= chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="document"
)

client=OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

def extract(file_path:str) -> str:
    reader = PdfReader(file_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + '\n\n'

    return text

def chunk_text(text:str, chunk_size:int = 1000, chunk_overlap:int = 200):
    chunks = []

    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - chunk_overlap

    return chunks

def text_embedding(text:str):
    response=client.embeddings.create(
            model="nomic-embed-text",
            input=text
        )

    return response.data[0].embedding

@app.post("/upload")
def upload(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    content = file.file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    text = extract(file_path)

    chunks = chunk_text(text)

    for chunk in chunks:
        embedding = text_embedding(chunk)
        collection.add(
            ids=[str(uuid.uuid4())],
            documents=[chunk],
            embeddings=embedding,
            metadatas=[{
                "filename": file.filename
            }]
        )
    return { "message": "Successfully uploaded.", "chunks": len(chunks)}

@app.post("/ask")
def askAI(ask:str):
    ask_embeddings= text_embedding(ask)

    results = collection.query(
        query_embeddings=[ask_embeddings], 
        n_results=3
    )

    document = results["documents"][0]

    context= "\n\n".join(document)

    prompt= f"""
    You are a helpful PDF Assistant.

    Answer the users question using only information provided in the context

    If the answer is not available in the context
    say information not availble in the document

    Context: {context}
    Question: {ask}
    """

    response=client.responses.create(
        model="gemma4",
        input=[{ "role": "user", "content": prompt}]
    )

    return {"Ask": ask, "Result": response.output_text }