import json
import logging
from dataclasses import asdict
from app.api.schemas import Chat
from fastapi import APIRouter, Depends
from app.api.deps import get_chat_service, limit_control
from fastapi.sse import EventSourceResponse, ServerSentEvent
from app.services.chat import ChatService, TokenEvent, ErrorEvent, FinalEvent

router = APIRouter()

@router.post("/chat", response_class=EventSourceResponse, dependencies=[Depends(limit_control)])
def chat(body: Chat, chat_service: ChatService = Depends(get_chat_service)):
    call = chat_service.chat(body.session_id, body.user_name, body.query.prompt)

    for event in call:
        match event:
            case TokenEvent():
                yield ServerSentEvent(raw_data=event.delta, event="token")
                
            case FinalEvent():
                text = asdict(event)
                yield ServerSentEvent(data=text, event="final")
                
            case ErrorEvent():
                yield ServerSentEvent(raw_data=event.message, event="error")
                
    yield ServerSentEvent(raw_data="[DONE]", event="done")
