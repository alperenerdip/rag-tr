from pydantic import BaseModel, Field

class Query(BaseModel):
    prompt: str = Field(max_length=600)

class Chat(BaseModel):
    query: Query
    user_name: str
    session_id: str
