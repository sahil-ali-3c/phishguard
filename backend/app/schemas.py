from pydantic import BaseModel, EmailStr, Field
from typing import Optional
from datetime import datetime

class UserCreate(BaseModel):
    full_name: str = Field(..., max_length=255)
    email: EmailStr
    password: str = Field(..., min_length=8)

class UserRead(BaseModel):
    id: int
    full_name: str
    email: EmailStr
    created_at: datetime
    class Config:
            from_attributes = True

class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"

class TokenData(BaseModel):
    email: Optional[EmailStr] = None

class URLScanRequest(BaseModel):
    url: str


class ScanFeedbackRequest(BaseModel):
    is_correct: bool
    notes: Optional[str] = Field(default=None, max_length=500)
