from fastapi import APIRouter, Depends
from ..dependencies import get_current_user

router = APIRouter()

@router.get("")
def profile(current_user=Depends(get_current_user)):
    return {"id": current_user.id, "full_name": current_user.full_name, "email": current_user.email,
            "created_at": current_user.created_at}
