import os
import httpx
from fastapi import FastAPI, HTTPException
from app.config import Config
from pydantic import BaseModel, Field


app = FastAPI(title="llmops-agent-api", version="0.1.0")
config = Config()

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Question ou demande utilisateur")
    model: str | None = Field(default=None, description="Alias du modèle sur LiteLLM Proxy")
    
class ChatResponse(BaseModel):
    model: str
    reply: str
    
@app.get("/health")
def health():
    return {"status": 200, "message": "llmops-agent-api is running."}


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    selectedModel = request.model or config.LITELLM_MODEL
    headers ={"Content-Type": "application/json"}
    if config.LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {config.LITELLM_MASTER_KEY}"
    
    body={
        "model": selectedModel,
        "messages": [
            {
                "role": "system",
                "content": "Tu es un assistant Support IT concis et clair. Réponds en français.",
            },
            {"role": "user", "content": request.message}
        ]
    }
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp= await client.post(f"{config.LITELLM_BASE_URL}/v1/chat/completions", json=body, headers=headers)        
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"Erreur de requête vers LiteLLM Proxy: {str(e)}")
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"Erreur de LiteLLM Proxy: {resp.text}")
    data = resp.json()
    try:
        reply = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as err:   
        raise HTTPException(status_code=500, detail=f"Réponse inattendue de LiteLLM Proxy: {data}")
    return ChatResponse(model=selectedModel, reply=reply)