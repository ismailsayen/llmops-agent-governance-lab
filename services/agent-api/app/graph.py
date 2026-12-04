import httpx

from .config import Config
from typing import Literal, TypedDict
from fastapi import HTTPException,APIRouter
from langgraph.graph import StateGraph,START,END
from pydantic import BaseModel, Field

router = APIRouter(prefix="/graph")
config = Config()


IntentType = Literal["auth_issue", "ticket_request", "general_it"]

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Question ou demande utilisateur")
    model: str | None = Field(default=None, description="Alias du modèle sur LiteLLM Proxy")
    
class ChatResponse(BaseModel):
    model: str
    intent: IntentType
    reply: str

class AgentState(TypedDict):
    message: str
    model: str
    intent: IntentType
    reply: str


async def _chat_completion(model: str, system_prompt:str, user_prompt: str)->str:
    headers ={"Content-Type": "application/json"}
    if config.LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {config.LITELLM_MASTER_KEY}"
    body={
        "model": model,
        "temperature":0.6,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            resp = await client.post(f"{config.LITELLM_BASE_URL}/v1/chat/completions", json=body, headers=headers)
        except httpx.RequestError as e:
                raise HTTPException(status_code=502, detail=f"Erreur de requête vers LiteLLM Proxy: {str(e)}")
    if resp.status_code != 200:
        raise HTTPException(status_code=resp.status_code, detail=f"Erreur de LiteLLM Proxy: {resp.text}")

    data = resp.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Format de réponse inattendu : {data}",
        ) from exc
    
async def classify_intent_node(state:AgentState)->dict:
    raw = await _chat_completion(
        model=state["model"],
        system_prompt=(
            "Classe le message en un seul mot parmi : auth_issue, ticket_request, general_it. "
            "Ne rédige aucune phrase, uniquement le mot exact."
        ),
        user_prompt=state["message"]
    )
    
    normalized=raw.lower().strip().strip("`\"'.,;")
    if "auth" in normalized or "mot de passe" in state["message"].lower():
        intent: IntentType = "auth_issue"
    elif "ticket" in normalized or "ticket" in state["message"].lower():
        intent = "ticket_request"
    else:
        intent = "general_it"
    return {"intent": intent}

async def generate_reply_node(state:AgentState)->dict:
    instructions_by_intent = {
        "auth_issue": (
            "Tu es un assistant Support IT. Donne une réponse courte, claire et prudente "
            "pour un problème de compte/identifiant/mot de passe, en français."
        ),
        "ticket_request": (
            "Tu es un assistant Support IT. Explique brièvement comment vérifier ou ouvrir un ticket "
            "en demandant l'identifiant du ticket si besoin, en français."
        ),
        "general_it": (
            "Tu es un assistant Support IT concis et clair. Réponds en français."
        ),
    }
    system_prompt=instructions_by_intent[state["intent"]]
    raw_reply = await _chat_completion(
        model=state["model"],
        system_prompt=system_prompt,
        user_prompt=state["message"]
    )
    return {"reply": raw_reply.strip()}

graph_builder = StateGraph(AgentState)
graph_builder.add_node("classify_intent", classify_intent_node)
graph_builder.add_node("generate_reply", generate_reply_node)
graph_builder.add_edge(START, "classify_intent")
graph_builder.add_edge("classify_intent", "generate_reply")
graph_builder.add_edge("generate_reply", END)
agent_graph = graph_builder.compile()



@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    selectedModel = request.model or config.LITELLM_MODEL
    try:
        result =await agent_graph.ainvoke(
            {
                "message": request.message,
                "model": selectedModel,
                "intent": "general_it",  
                "reply": ""
            }
        )    
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"Erreur de requête vers LiteLLM Proxy: {str(e)}")
 
    return ChatResponse(model=selectedModel, intent=result["intent"], reply=result["reply"])