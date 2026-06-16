from fastapi import APIRouter, HTTPException
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.carbon import ChatMessage
from services.ai_coach import get_coach_response

router = APIRouter()


@router.post("/chat")
async def chat(msg: ChatMessage):
    try:
        response = await get_coach_response(msg.message, msg.user_context)
        return {"response": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
