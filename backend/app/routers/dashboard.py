"""Dashboard router providing statistics for the UI.

Endpoints:
- GET /stats -> overall counts
- GET /recent-scans -> latest scan entries
"""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from ..dependencies import get_current_user, get_db
from ..models import Scan

router = APIRouter()

@router.get("/stats")
def get_stats(current_user = Depends(get_current_user), db: Session = Depends(get_db)):
    total_scans = db.query(Scan).filter(Scan.user_id == current_user.id).count()
    phishing_scans = db.query(Scan).filter(Scan.user_id == current_user.id, Scan.risk_level == "High").count()
    legit_scans = db.query(Scan).filter(Scan.user_id == current_user.id, Scan.risk_level == "Low").count()
    return {
        "total_scans": total_scans,
        "phishing_scans": phishing_scans,
        "legitimate_scans": legit_scans,
    }

@router.get("/recent-scans")
def recent_scans(current_user = Depends(get_current_user), db: Session = Depends(get_db)):
    scans = (
        db.query(Scan)
        .filter(Scan.user_id == current_user.id)
        .order_by(Scan.created_at.desc())
        .limit(10)
        .all()
    )
    return [
        {
            "id": s.id,
            "scan_type": s.scan_type.value,
            "prediction": s.final_prediction,
            "risk_level": s.risk_level,
            "created_at": s.created_at,
        }
        for s in scans
    ]
