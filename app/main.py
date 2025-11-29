from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from supabase import create_client, Client
import os
from dotenv import load_dotenv
from pydantic import BaseModel
from .core.ingestion import ingest_pdf, ingest_text, scrape_url
from .core.ai_processor import generate_tags, generate_summary, create_embedding

load_dotenv()

app = FastAPI(title="SaaS Notes MVP API")

# Setup Supabase
url: str = os.getenv("SUPABASE_URL")
key: str = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(url, key)

class URLRequest(BaseModel):
    url: str
    user_id: str

@app.get("/")
def read_root():
    return {"status": "MindFlow SaaS MVP is running 🚀"}

@app.post("/documents/upload_pdf")
async def upload_pdf(user_id: str, file: UploadFile = File(...)):
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")
    
    content_bytes = await file.read()
    doc_data = ingest_pdf(content_bytes)
    
    return process_and_save(doc_data['content'], user_id, file.filename, "pdf")

@app.post("/documents/ingest_url")
async def ingest_url_endpoint(request: URLRequest):
    doc_data = scrape_url(request.url)
    return process_and_save(doc_data['content'], request.user_id, request.url, "url")

def process_and_save(text: str, user_id: str, title: str, source_type: str):
    # 1. AI Processing
    tags = generate_tags(text)
    summary = generate_summary(text)
    embedding = create_embedding(text)
    
    # 2. Save to Supabase
    data = {
        'user_id': user_id,
        'title': title,
        'content': text,
        'tags': tags,
        'summary': summary,
        'embedding': embedding,
        'source_type': source_type
    }
    
    try:
        response = supabase.table('documents').insert(data).execute()
        return {"status": "success", "data": response.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/search")
async def search(query: str = Body(...), user_id: str = Body(...)):
    # 1. Embed query
    query_embedding = create_embedding(query)
    
    # 2. Semantic search (RPC call to Supabase function)
    try:
        result = supabase.rpc('match_documents', {
            'query_embedding': query_embedding,
            'match_threshold': 0.7,
            'match_count': 5,
            'p_user_id': user_id 
        }).execute()
        return {"results": result.data}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)