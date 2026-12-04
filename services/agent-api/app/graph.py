import httpx
import re

from .config import Config
from typing import Literal, TypedDict
from fastapi import HTTPException,APIRouter
from langgraph.graph import StateGraph,START,END
from pydantic import BaseModel, Field
from utils.readData import get_faq_by_id, get_ticket, load_faq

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
    ticket_data: dict[str, any] | None
    faq_matches: list[dict[str, str]]
    reply: str


async def _chat_completion(model: str, system_prompt:str, user_prompt: str, temperature: float = 0.2,max_tokens: int = 350,)->str:
    headers ={"Content-Type": "application/json"}
    if config.LITELLM_MASTER_KEY:
        headers["Authorization"] = f"Bearer {config.LITELLM_MASTER_KEY}"
    body={
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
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
        user_prompt=state["message"],
        temperature=0.0,
        max_tokens=10
    )
    
    normalized=raw.lower().strip().strip("`\"'.,;")
    msg_lower = state["message"].lower()
    has_ticket_id = bool(re.search(r"\bT\d+-\d+\b", state["message"], re.IGNORECASE))
    if has_ticket_id or "ticket" in normalized or "ticket" in msg_lower:
        intent: IntentType = "ticket_request"
    elif "auth" in normalized or any(k in msg_lower for k in ("mot de passe", "connexion", "compte", "login")):
        intent = "auth_issue"
    else:
        intent = "general_it"
    print(f"Classified intent: {intent} (raw: '{raw}')")
    return {"intent": intent}

def _extract_ticket_candidate(message: str) -> str:
    match = re.search(r"\b(T\d+-\d+)\b", message, re.IGNORECASE)
    if match:
        return match.group(1)
    return message.strip()

def lookup_ticket_node(state: AgentState) -> dict[str, any]:
    candidate = _extract_ticket_candidate(state["message"])
    ticket = get_ticket(candidate)
    print(f"Lookup ticket: {candidate} -> {ticket}")
    return {"ticket_data": ticket}

def lookup_faq_node(state: AgentState) -> dict[str, any]:
    # Si un ID FAQ explicite est mentionné (ex: FAQ-01)
    id_match = re.search(r"\b(FAQ-[A-Za-z0-9_-]+)\b", state["message"], re.IGNORECASE)
    if id_match:
        by_id = get_faq_by_id(id_match.group(1))
        if by_id:
            return {"faq_matches": [by_id]}
    faqs=load_faq()
    words = [w for w in re.findall(r"\b\w+\b", state["message"].lower()) if len(w) > 2]
    scored_faqs: list[tuple[int, dict[str, str]]] = []
    for item in faqs:
        haystack = f"{item.get('topic', '')} {item.get('keywords', '')} {item.get('answer', '')}".lower()
        score = sum(1 for tok in words if tok in haystack)
        if score > 0:
                scored_faqs.append((score, item))
    scored_faqs.sort(key=lambda x: x[0], reverse=True)
    print(f"Lookup FAQ: {state['message']} -> {len(scored_faqs)} matches")
    return {"faq_matches": [item for _, item in scored_faqs[:2]]}

def route_after_intent(state: AgentState) -> Literal["lookup_ticket", "lookup_faq"]:
    if state["intent"] == "ticket_request":
        return "lookup_ticket"
    return "lookup_faq"

async def draft_reply_node(state: AgentState) -> dict[str, any]:
    context:list[str] = []
    if state.get("ticket_data"):
        t = state["ticket_data"]
        context.append(
            f"Ticket trouvé -> ID: {t['id']}, Système: {t['system_id']}, Type: {t['type']}, "
            f"Statut: {t['status']}, Priorité: {t['priority']}, Ouvert le: {t['opened']}, "
            f"Heures de clôture: {t['hours_to_close']}h."
        )
    elif state["intent"]=="ticket_request":
        context.append(
            "Aucun ticket trouvé pour cet identifiant. Demande poliment l'identifiant exact du ticket (ex. Txx-xxx)."
        )
    if state.get("faq_matches"):
        for faq in state["faq_matches"]:
            context.append(
                f"FAQ [{faq['id']}] ({faq['topic']}) : {faq['answer']}"
            )
    context_text = "\n".join(context) if context else "Aucune donnée interne trouvée."
    system_prompt = (
        "Tu es un assistant Support IT strictement factuel et concis. Réponds en français.\n"
        "Règles impératives :\n"
        "1. Utilise UNIQUEMENT les informations du contexte interne fourni.\n"
        "2. N'invente aucun exemple, définition ou étape absente du contexte.\n"
        "3. Ne répète jamais la même information et n'ajoute pas de phrase de conclusion générique."
    )
    user_prompt = (
        f"Question utilisateur : {state['message']}\n\n"
        f"Contexte interne :\n{context_text}\n\n"
        "Donne une réponse courte, directe et sans répétition."
    )
    
    reply = await _chat_completion(
        model=state["model"],
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=0.0,
        max_tokens=350
    )
    return {"reply": reply}
    
    
graph_builder = StateGraph(AgentState)
graph_builder.add_node("classify_intent", classify_intent_node)
graph_builder.add_node("lookup_ticket", lookup_ticket_node)
graph_builder.add_node("lookup_faq", lookup_faq_node)
graph_builder.add_node("draft_reply", draft_reply_node)
graph_builder.add_edge(START, "classify_intent")
graph_builder.add_conditional_edges("classify_intent",route_after_intent,
                                        {
                                            "lookup_ticket": "lookup_ticket",
                                            "lookup_faq": "lookup_faq",
                                        },
                                    )
graph_builder.add_edge("lookup_ticket", "draft_reply")
graph_builder.add_edge("lookup_faq", "draft_reply")
graph_builder.add_edge("draft_reply", END)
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
                "ticket_data": None,
                "faq_matches": [],
                "reply": ""
            }
        )    
    except httpx.RequestError as e:
        raise HTTPException(status_code=502, detail=f"Erreur de requête vers LiteLLM Proxy: {str(e)}")
 
    return ChatResponse(model=selectedModel, intent=result["intent"], reply=result["reply"])