from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import pipeline
import tempfile
import os

app = FastAPI()

# Embedding modeli - bir marta yuklanadi
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# LLM - bir marta yuklanadi
pipe = pipeline("text-generation", model="gpt2", max_new_tokens=100)
llm = HuggingFacePipeline(pipeline=pipe)

class Question(BaseModel):
    question: str

@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
    <head><title>RAG Document Q&A</title></head>
    <body style="font-family:Arial; max-width:700px; margin:50px auto; padding:20px">
        <h1>📄 Document Q&A with RAG</h1>
        <p>Powered by LangChain + GPT2 + ChromaDB</p>
        
        <h3>1. Upload PDF</h3>
        <input type="file" id="pdf" accept=".pdf"><br><br>
        <button onclick="upload()">Upload PDF</button>
        <p id="upload_status"></p>
        
        <h3>2. Ask Question</h3>
        <input type="text" id="question" placeholder="Ask something..." 
            style="width:100%; padding:10px; font-size:16px"><br><br>
        <button onclick="ask()">Ask</button>
        <h3 id="answer"></h3>
        
        <script>
        async function upload() {
            const file = document.getElementById("pdf").files[0];
            const form = new FormData();
            form.append("file", file);
            const r = await fetch("/upload", {method: "POST", body: form});
            const d = await r.json();
            document.getElementById("upload_status").innerText = d.message;
        }
        async function ask() {
            const q = document.getElementById("question").value;
            const r = await fetch("/ask", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({question: q})
            });
            const d = await r.json();
            document.getElementById("answer").innerText = "Answer: " + d.answer;
        }
        </script>
    </body>
    </html>
    """

vectorstore = None

@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    global vectorstore
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    
    loader = PyPDFLoader(tmp_path)
    pages = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(pages)
    
    vectorstore = Chroma.from_documents(chunks, embeddings)
    return {"message": f"✅ PDF yuklandi! {len(chunks)} ta bo'lak yaratildi."}

@app.post("/ask")
def ask_question(q: Question):
    if not vectorstore:
        return {"answer": "Avval PDF yuklang!"}
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    
    prompt = PromptTemplate(
        template="Context: {context}\nQuestion: {question}\nAnswer:",
        input_variables=["context", "question"]
    )
    
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt}
    )
    
    answer = qa.run(q.question)
    return {"answer": answer}
