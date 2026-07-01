from pydantic import BaseModel

class RequestSchema(BaseModel):
    text: str