from typing import Dict, List, Any, Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HummanMessage, AIMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
from langchain.tools import BaseTool
from pydantic import BaseModel, Field
import json
import redis
import os
from datetime import datetime 

redis_client = redis.from_url(os.getenv('REDIS_URL'))

class AgentState(BaseModel):
    messages: List[Dict[str, Any]]= []
    phone_numberL: str
    current_intent: Optional[str]= None
    context: Dict[str, Any]= {}


llm= ChatGoogleGenerativeAI(model = 'gemini-2.0-flash', temperature = 0.8)

def message_intention(state: AgentState):
    if not 