from fastapi import FastAPI
from app.graph import router


app = FastAPI(title="llmops-agent-api", version="0.1.0")
app.include_router(router)

    
@app.get("/health")
def health():
    return {"status": 200, "message": "llmops-agent-api is running."}


