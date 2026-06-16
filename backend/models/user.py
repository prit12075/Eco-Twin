from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class User(BaseModel):
    id: str
    name: str
    email: str
    created_at: datetime = datetime.now()
