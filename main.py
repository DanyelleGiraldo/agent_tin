
# models.py
from sqlalchemy import create_engine, Column, String, DateTime, Boolean, Text, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import os

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./whatsapp_bot.db")
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class Conversation(Base):
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    phone_number = Column(String, index=True)
    message = Column(Text)
    response = Column(Text)
    is_from_user = Column(Boolean, default=True)
    timestamp = Column(DateTime, default=datetime.utcnow)
    requires_human = Column(Boolean, default=False)
    human_response = Column(Text, nullable=True)
    status = Column(String, default="pending")  # pending, resolved, escalated

Base.metadata.create_all(bind=engine)

# agent.py
from typing import Dict, List, Any, Optional
from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
import json
import redis
import os
from datetime import datetime

# Configuración Redis para estado del agente
redis_client = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))

class AgentState(BaseModel):
    messages: List[Dict[str, Any]] = []
    phone_number: str
    current_intent: Optional[str] = None
    requires_human: bool = False
    context: Dict[str, Any] = {}
    escalation_reason: Optional[str] = None

class IntentClassificationTool(BaseTool):
    name = "classify_intent"
    description = "Clasifica la intención del mensaje del usuario"
    
    def _run(self, message: str) -> Dict[str, Any]:
        # Aquí podrías usar un modelo más sofisticado para clasificación
        intents = {
            "saludo": ["hola", "buenos días", "buenas tardes", "hey"],
            "problema_tecnico": ["no funciona", "error", "problema", "falla"],
            "consulta_producto": ["precio", "producto", "información", "características"],
            "soporte": ["ayuda", "support", "asistencia"],
            "queja": ["molesto", "enojado", "terrible", "malo", "pésimo"],
            "despedida": ["adiós", "gracias", "bye", "hasta luego"]
        }
        
        message_lower = message.lower()
        for intent, keywords in intents.items():
            if any(keyword in message_lower for keyword in keywords):
                return {"intent": intent, "confidence": 0.8}
        
        return {"intent": "general", "confidence": 0.5}

class EscalationTool(BaseTool):
    name = "escalate_to_human"
    description = "Escala la conversación a un humano cuando es necesario"
    
    def _run(self, reason: str) -> str:
        return f"Conversación escalada por: {reason}"

class WhatsAppAgent:
    def __init__(self):
        self.llm = ChatOpenAI(
            model="gpt-4",
            temperature=0.7,
            api_key=os.getenv("OPENAI_API_KEY")
        )
        
        self.tools = [IntentClassificationTool(), EscalationTool()]
        self.tool_node = ToolNode(self.tools)
        
        # Crear el grafo de estados
        self.workflow = self._create_workflow()
        self.app = self.workflow.compile()

    def _create_workflow(self):
        workflow = StateGraph(AgentState)
        
        # Nodos del flujo
        workflow.add_node("classify", self._classify_intent)
        workflow.add_node("generate_response", self._generate_response)
        workflow.add_node("check_escalation", self._check_escalation)
        workflow.add_node("escalate", self._escalate_to_human)
        workflow.add_node("tools", self.tool_node)
        
        # Definir el flujo
        workflow.set_entry_point("classify")
        
        workflow.add_edge("classify", "generate_response")
        workflow.add_edge("generate_response", "check_escalation")
        
        # Condicionales
        workflow.add_conditional_edges(
            "check_escalation",
            self._should_escalate,
            {
                "escalate": "escalate",
                "end": END
            }
        )
        
        workflow.add_edge("escalate", END)
        
        return workflow

    def _classify_intent(self, state: AgentState) -> AgentState:
        """Clasifica la intención del último mensaje"""
        if state.messages:
            last_message = state.messages[-1]["content"]
            intent_tool = IntentClassificationTool()
            result = intent_tool._run(last_message)
            state.current_intent = result["intent"]
            state.context["intent_confidence"] = result["confidence"]
        
        return state

    def _generate_response(self, state: AgentState) -> AgentState:
        """Genera una respuesta usando el LLM"""
        system_prompt = self._get_system_prompt(state.current_intent)
        
        # Construir el historial de mensajes
        messages = [SystemMessage(content=system_prompt)]
        
        for msg in state.messages[-5:]:  # Últimos 5 mensajes para contexto
            if msg["role"] == "user":
                messages.append(HumanMessage(content=msg["content"]))
            else:
                messages.append(AIMessage(content=msg["content"]))
        
        # Generar respuesta
        response = self.llm(messages)
        
        # Agregar respuesta al estado
        state.messages.append({
            "role": "assistant",
            "content": response.content,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        return state

    def _check_escalation(self, state: AgentState) -> AgentState:
        """Verifica si se necesita escalación humana"""
        escalation_intents = ["queja", "problema_tecnico"]
        
        if state.current_intent in escalation_intents:
            state.requires_human = True
            state.escalation_reason = f"Intent detectado: {state.current_intent}"
        
        # Verificar si el usuario solicita explícitamente hablar con humano
        last_message = state.messages[-2]["content"].lower() if len(state.messages) >= 2 else ""
        human_requests = ["hablar con persona", "agente humano", "operador", "supervisor"]
        
        if any(request in last_message for request in human_requests):
            state.requires_human = True
            state.escalation_reason = "Usuario solicitó agente humano"
        
        return state

    def _should_escalate(self, state: AgentState) -> str:
        """Decide si escalar o terminar"""
        return "escalate" if state.requires_human else "end"

    def _escalate_to_human(self, state: AgentState) -> AgentState:
        """Maneja la escalación a humano"""
        escalation_message = """
        He detectado que necesitas asistencia especializada. 
        Un agente humano revisará tu consulta y te responderá pronto.
        Mientras tanto, puedes seguir escribiendo y yo intentaré ayudarte.
        """
        
        state.messages.append({
            "role": "assistant",
            "content": escalation_message.strip(),
            "timestamp": datetime.utcnow().isoformat(),
            "escalated": True
        })
        
        return state

    def _get_system_prompt(self, intent: str) -> str:
        """Obtiene el prompt del sistema basado en la intención"""
        base_prompt = """
        Eres un asistente virtual especializado en atención al cliente para WhatsApp.
        Debes ser amable, profesional y útil. Responde de manera concisa pero completa.
        """
        
        intent_prompts = {
            "saludo": base_prompt + "\nEl usuario te está saludando. Responde de manera amigable y pregunta cómo puedes ayudar.",
            "problema_tecnico": base_prompt + "\nEl usuario tiene un problema técnico. Intenta ayudar paso a paso.",
            "consulta_producto": base_prompt + "\nEl usuario pregunta sobre productos. Proporciona información útil.",
            "queja": base_prompt + "\nEl usuario tiene una queja. Muestra empatía y busca soluciones.",
            "despedida": base_prompt + "\nEl usuario se está despidiendo. Responde cordialmente."
        }
        
        return intent_prompts.get(intent, base_prompt)

    async def process_message(self, phone_number: str, message: str) -> Dict[str, Any]:
        """Procesa un mensaje de WhatsApp"""
        # Recuperar estado de conversación desde Redis
        state_key = f"conversation:{phone_number}"
        stored_state = redis_client.get(state_key)
        
        if stored_state:
            state_data = json.loads(stored_state)
            state = AgentState(**state_data)
        else:
            state = AgentState(phone_number=phone_number, messages=[])
        
        # Agregar nuevo mensaje
        state.messages.append({
            "role": "user",
            "content": message,
            "timestamp": datetime.utcnow().isoformat()
        })
        
        # Procesar con el agente
        result = await self.app.ainvoke(state)
        
        # Guardar estado actualizado
        redis_client.setex(
            state_key,
            3600,  # 1 hora de expiración
            json.dumps(result.dict())
        )
        
        return {
            "response": result.messages[-1]["content"] if result.messages else "Lo siento, no pude procesar tu mensaje.",
            "requires_human": result.requires_human,
            "escalation_reason": result.escalation_reason,
            "intent": result.current_intent
        }

# main.py
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import JSONResponse
from sqlalchemy.orm import Session
from twilio.rest import Client
from twilio.twiml.messaging_response import MessagingResponse
import os
from datetime import datetime
import asyncio
from agent import WhatsAppAgent
from models import SessionLocal, Conversation

app = FastAPI(title="WhatsApp Bot Agent")

# Configuración Twilio
twilio_client = Client(
    os.getenv("TWILIO_ACCOUNT_SID"),
    os.getenv("TWILIO_AUTH_TOKEN")
)

# Instancia del agente
agent = WhatsAppAgent()

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.post("/webhook/whatsapp")
async def whatsapp_webhook(request: Request, db: Session = Depends(get_db)):
    """Webhook para recibir mensajes de WhatsApp"""
    form_data = await request.form()
    
    phone_number = form_data.get("From", "").replace("whatsapp:", "")
    message_body = form_data.get("Body", "")
    
    if not phone_number or not message_body:
        raise HTTPException(status_code=400, detail="Datos incompletos")
    
    # Guardar mensaje en BD
    conversation = Conversation(
        phone_number=phone_number,
        message=message_body,
        is_from_user=True
    )
    db.add(conversation)
    db.commit()
    
    try:
        # Procesar mensaje con el agente
        result = await agent.process_message(phone_number, message_body)
        
        # Guardar respuesta en BD
        response_record = Conversation(
            phone_number=phone_number,
            message=message_body,
            response=result["response"],
            is_from_user=False,
            requires_human=result["requires_human"],
            status="escalated" if result["requires_human"] else "resolved"
        )
        db.add(response_record)
        db.commit()
        
        # Enviar respuesta por WhatsApp
        response = MessagingResponse()
        response.message(result["response"])
        
        return JSONResponse(
            content={"message": "Mensaje procesado"},
            headers={"Content-Type": "application/xml"}
        )
        
    except Exception as e:
        print(f"Error procesando mensaje: {e}")
        # Respuesta de fallback
        response = MessagingResponse()
        response.message("Lo siento, hay un problema técnico. Un agente te contactará pronto.")
        
        return JSONResponse(
            content={"error": str(e)},
            status_code=500
        )

@app.get("/conversations")
async def get_conversations(
    pending_only: bool = False,
    db: Session = Depends(get_db)
):
    """Obtiene las conversaciones para revisión humana"""
    query = db.query(Conversation)
    
    if pending_only:
        query = query.filter(
            Conversation.requires_human == True,
            Conversation.status == "escalated"
        )
    
    conversations = query.order_by(Conversation.timestamp.desc()).limit(50).all()
    
    return {
        "conversations": [
            {
                "id": conv.id,
                "phone_number": conv.phone_number,
                "message": conv.message,
                "response": conv.response,
                "requires_human": conv.requires_human,
                "timestamp": conv.timestamp,
                "status": conv.status
            }
            for conv in conversations
        ]
    }

@app.post("/conversations/{conversation_id}/respond")
async def human_response(
    conversation_id: int,
    response_data: dict,
    db: Session = Depends(get_db)
):
    """Permite a un humano responder a una conversación"""
    conversation = db.query(Conversation).filter(
        Conversation.id == conversation_id
    ).first()
    
    if not conversation:
        raise HTTPException(status_code=404, detail="Conversación no encontrada")
    
    human_response_text = response_data.get("response", "")
    
    if not human_response_text:
        raise HTTPException(status_code=400, detail="Respuesta vacía")
    
    # Actualizar registro
    conversation.human_response = human_response_text
    conversation.status = "resolved"
    db.commit()
    
    # Enviar respuesta por WhatsApp
    try:
        twilio_client.messages.create(
            body=human_response_text,
            from_=os.getenv("TWILIO_PHONE_NUMBER"),
            to=f"whatsapp:{conversation.phone_number}"
        )
        
        return {"message": "Respuesta enviada correctamente"}
        
    except Exception as e:
        raise HTTPException(
            status_code=500, 
            detail=f"Error enviando mensaje: {str(e)}"
        )

@app.get("/dashboard/stats")
async def get_dashboard_stats(db: Session = Depends(get_db)):
    """Estadísticas para el dashboard"""
    total_conversations = db.query(Conversation).count()
    pending_human = db.query(Conversation).filter(
        Conversation.requires_human == True,
        Conversation.status == "escalated"
    ).count()
    
    resolved_today = db.query(Conversation).filter(
        Conversation.timestamp >= datetime.utcnow().date(),
        Conversation.status == "resolved"
    ).count()
    
    return {
        "total_conversations": total_conversations,
        "pending_human_review": pending_human,
        "resolved_today": resolved_today,
        "automation_rate": ((total_conversations - pending_human) / max(total_conversations, 1)) * 100
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)