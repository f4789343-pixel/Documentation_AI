from langchain_community.document_loaders import (TextLoader,PyPDFLoader,CSVLoader,Docx2txtLoader)
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_openrouter import ChatOpenRouter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.embeddings import Embeddings
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import os
import requests
import time
load_dotenv()

app = FastAPI()

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR/"frontend"

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
  question: str

class OpenRouterEmbeddings(Embeddings):
  model_name = "openai/text-embedding-3-small"
  batch_size = 64

  def _embed(self, texts):
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
      raise HTTPException(status_code=503, detail="OPENROUTER_API_KEY is not configured.")

    embeddings = []
    for start_index in range(0, len(texts), self.batch_size):
      batch = texts[start_index:start_index + self.batch_size]
      try:
        response = requests.post(
          "https://openrouter.ai/api/v1/embeddings",
          headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
          },
          json={"model": self.model_name, "input": batch},
          timeout=60,
        )
        response.raise_for_status()
      except requests.HTTPError as error:
        response_text = error.response.text[:500] if error.response is not None else str(error)
        raise HTTPException(
          status_code=502,
          detail=f"OpenRouter embedding request failed: {response_text}",
        ) from error
      except requests.RequestException as error:
        raise HTTPException(
          status_code=502,
          detail="Could not connect to OpenRouter embeddings.",
        ) from error

      try:
        data = response.json()["data"]
        indexed_embeddings = sorted(data, key=lambda item: item["index"])
        if [item["index"] for item in indexed_embeddings] != list(range(len(batch))):
          raise ValueError("Embedding response indexes did not match the request.")
        embeddings.extend(item["embedding"] for item in indexed_embeddings)
      except (KeyError, TypeError, ValueError, requests.exceptions.JSONDecodeError) as error:
        raise HTTPException(
          status_code=502,
          detail="OpenRouter returned an invalid embedding response.",
        ) from error

    return embeddings

  def embed_documents(self, texts):
    return self._embed(texts)

  def embed_query(self, text):
    return self._embed([text])[0]

@app.get("/api/health")
def health():
    return {"status": "Backend is working"}

def hybrid_retriever(chunks, vector_db):
  keyword_search = BM25Retriever.from_documents(chunks, k=3)
  vector_search = vector_db.as_retriever(search_type="mmr",search_kwargs={"k":3, "fetch_k":15, "lambda_mult":0.5})# k:3 return top 3 relevent chunks, fetch_k:15 selects the up to 15 candidates while top k selects more relevent from them.
  hybrid_search = EnsembleRetriever(retrievers=[keyword_search, vector_search], weights=[0.5,0.5])
  return hybrid_search

@app.post("/upload")
def load_documents(files: list[UploadFile] = File(...)):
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

 text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
 chunks = text_splitter.split_documents(documents)
 start = time.perf_counter()
 embedding_model = OpenRouterEmbeddings()
 vector_db = Chroma(
  collection_name="information_openrouter_text_embedding_3_small_1536",
  embedding_function=embedding_model,
 )
 vector_db.add_documents(chunks)
 end = time.perf_counter()
 print(f"embed storing: {end - start:.2f}s")
 retriever_model = hybrid_retriever(chunks, vector_db)
 app.state.retriever_model = retriever_model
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