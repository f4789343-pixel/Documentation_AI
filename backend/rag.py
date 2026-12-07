from langchain_community.document_loaders import (TextLoader,PyPDFLoader,CSVLoader,Docx2txtLoader)
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.embeddings import Embeddings
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory, gettempdir
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
import requests
import uuid
import time
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
app = FastAPI(title="Documentation AI", version="1.0.0")
FRONTEND_DIR = BASE_DIR/"frontend"
CHROMA_DB_DIR = Path(
 os.getenv(
  "CHROMA_DB_DIR",
  str(Path(gettempdir()) / "documentation_ai_chroma")
  if os.getenv("VERCEL")
  else str(BASE_DIR / "chroma_db"),
 )
)
app.add_middleware(
 CORSMiddleware,
 allow_origins=["*"],
 allow_methods=["POST"],
 allow_headers=["*"],
)

class AskRequest(BaseModel):
  question: str

class CompatibleNomicEmbeddings(Embeddings):
 def __init__(self, model, task_type, query_task_type):
  self.api_key = os.getenv("NOMIC_API_KEY")
  if not self.api_key:
   raise ValueError("NOMIC_API_KEY environment variable is not set")
  self.model = model
  self.task_type = task_type
  self.query_task_type = query_task_type
  self.api_url = os.getenv("ATLAS_API_PATH", "https://api-atlas.nomic.ai").rstrip("/")

 def embed_documents(self, texts):
  return self._embed(texts, self.task_type)

 def embed_query(self, text):
  return self._embed([text], self.query_task_type)[0]

 def _embed(self, texts, task_type):
  if not all(isinstance(text, str) for text in texts):
   raise ValueError("Nomic only supports text documents, not images")
  batches = [texts[index:index + 10] for index in range(0, len(texts), 10)]
  with ThreadPoolExecutor(max_workers=min(10, len(batches)) or 1) as executor:
   results = executor.map(lambda batch: self._embed_batch(batch, task_type), batches)
   return [embedding for batch in results for embedding in batch]

 def _embed_batch(self, texts, task_type):
  response = requests.post(
   f"{self.api_url}/v1/embedding/text",
   headers={
    "Authorization": f"Bearer {self.api_key}",
    "User-Agent": "doc-bot/1.0",
   },
   json={
    "texts": texts,
    "model": self.model,
    "task_type": task_type,
    "dimensionality": None,
    "long_text_mode": "truncate",
   },
   timeout=60,
  )
  response.raise_for_status()
  return response.json()["embeddings"]

def hybrid_retriever(chunks, vector_db):
  keyword_search = BM25Retriever.from_documents(chunks, k=3)
  vector_search = vector_db.as_retriever(search_type="mmr",search_kwargs={"k":3, "fetch_k":15, "lambda_mult":0.5})# k:3 return top 3 relevent chunks, fetch_k:15 selects the up to 15 candidates while top k selects more relevent from them.
  hybrid_search = EnsembleRetriever(retrievers=[keyword_search, vector_search], weights=[0.5,0.5])
  return hybrid_search

@app.post("/upload")
def load_documents(files: list[UploadFile] = File(...)):
 t1 = time.perf_counter()
 documents = []
 for file in files:
  suffix = Path(file.filename or "").suffix.lower()
  loaders = {
  ".txt": lambda path: TextLoader(path, encoding="utf-8"),
  ".pdf": PyPDFLoader,
  ".docx": Docx2txtLoader,
  ".csv": CSVLoader,}
  loader_factory = loaders.get(suffix)
  if loader_factory is None:
   raise HTTPException(status_code=415, detail="Unsupported file type")
  with TemporaryDirectory() as temp_dir: # temporary folder for automatic deletion after process
   file_path = Path(temp_dir) / f"upload{suffix}" # it's useful for using operating in any system without bugs
   with file_path.open("wb") as destination:
    copyfileobj(file.file, destination) #copies uploaded file into destination file, it will copies chunks into destinaton instead of loading everything in ram which causes lagging and memory comsption with large files.
   documents.extend(loader_factory(str(file_path)).load())
 t2 = time.perf_counter()
 text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
 chunks = text_splitter.split_documents(documents)
 t3 = time.perf_counter()
 embedding_model = CompatibleNomicEmbeddings(
    model="nomic-embed-text-v1.5",
    task_type="search_document",
    query_task_type="search_query",
) # If I use different dimension embedding model than previous one then I must have to change it's collection name.
 vector_db = Chroma(
    collection_name="documents",
    embedding_function=embedding_model,
    persist_directory=str(CHROMA_DB_DIR),
 )
 vector_db.add_documents(chunks, ids=[str(uuid.uuid4()) for _ in chunks])
 t4 = time.perf_counter()
 retriever_model = hybrid_retriever(chunks, vector_db)
 app.state.retriever_model = retriever_model
 t5 = time.perf_counter()
 print(f"documet loading time: {t2-t1:.2f}")
 print(f"chunking time: {t3-t2:.2f}")
 print(f"embedings&storage time: {t4-t3:.2f}")
 print(f"retrieving time: {t5-t4:.2f}")
 return {"message": "Documents uploaded successfully"}


@app.post("/ask")
def ask_question(request: AskRequest):
 retriever_model = getattr(app.state, "retriever_model", None) # get attribute in app state, in app state retriever_model exist, 
 if retriever_model is None: # it will return else it will be None instead of crashing.
  raise HTTPException(status_code=409, detail="Upload a document before asking a question")

 start = time.perf_counter() 
 retrieving = retriever_model.invoke(request.question)
 context = " ".join(doc.page_content for doc in retrieving[:3])
 prompt = ChatPromptTemplate.from_template("""Answer the question using only the provided context.
    Keep the answer concise and direct.
    Do not include lengthy reasoning or explanations.
    Provide the answer in 3-5 sentences when possible.

    If the answer is unavailable in the context, say:
    "I don't know based on the provided documents."
     Context:
      {context}
     question:
      {question}
     answer:""")

 llm =  ChatOpenRouter(model="gpt-6-luna", temperature=0, max_tokens=300)# lower temperature may cause the model answer fixed while higher values allow more variation, max_token:300 the model can generate <= 300 tokens, 100 tokens == 75 words approaximatly. which are 225 words per 300 tokens roughly, it is not target model can generate lower than it but not greater than it.
 rag_chain = prompt | llm
 response = rag_chain.invoke({"context": context, "question": request.question})
 print(f"LLM response time: {time.perf_counter() - start:.2f}s")
 return {"answer": response.content}

app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True))
