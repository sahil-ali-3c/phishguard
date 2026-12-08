from datetime import datetime
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from ..dependencies import get_current_user, get_db
from ..models import Scan, ScanDetail, ScanTypeEnum
from ..schemas import URLScanRequest
from ..services.ml.url_classifier import classify_url, risk_level

router = APIRouter()

@router.post("")
def scan_url(request: URLScanRequest, current_user=Depends(get_current_user), db: Session=Depends(get_db)):
    url = request.url.strip()
    prediction, confidence, phishing_probability, model_version, indicators = classify_url(url)
    risk = risk_level(phishing_probability)
    scan = Scan(
        user_id=current_user.id,
        scan_type=ScanTypeEnum.URL,
        input_value=url,
        url_prediction=prediction,
        final_prediction=prediction,
        url_confidence=str(round(confidence * 100, 2)),
        risk_level=risk,
    )
    db.add(scan)
    db.flush()
    db.add(ScanDetail(scan_id=scan.id, suspicious_indicators=indicators,
                     model_version=model_version,
                     explanation=(
                         "Trained URL classifier assessment"
                         if model_version != "heuristic-v1"
                         else "Rule-based URL risk assessment"
                     )))
    db.commit()
    db.refresh(scan)
    return {"scan_id": scan.id, "prediction": prediction, "confidence": confidence, "risk_level": risk,
            "details": {"indicators": indicators, "model_version": model_version},
            "timestamp": scan.created_at or datetime.utcnow()}
