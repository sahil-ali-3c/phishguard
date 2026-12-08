import io
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy.orm import Session
from PIL import Image

from ..dependencies import get_current_user, get_db
from ..config import settings
from ..models import Scan, ScanDetail, ScanTypeEnum
from ..services.ml.image_classifier import classify_image

router = APIRouter()

@router.post("")
async def scan_image(
    file: UploadFile = File(...),
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    content = await file.read(settings.MAX_IMAGE_UPLOAD_BYTES + 1)
    if len(content) > settings.MAX_IMAGE_UPLOAD_BYTES:
        limit_mb = settings.MAX_IMAGE_UPLOAD_BYTES / (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"Image exceeds the {limit_mb:g} MB upload limit")

    try:
        image = Image.open(io.BytesIO(content))
        if image.format not in {"JPEG", "PNG", "WEBP"}:
            raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image")
        if image.width * image.height > 25_000_000:
            raise HTTPException(status_code=413, detail="Image dimensions are too large")
        image.verify()
        image = Image.open(io.BytesIO(content)).convert("RGB")
    except (Image.DecompressionBombError, OSError, ValueError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image")

    prediction, confidence, model_version = classify_image(image)
    risk_level = "High" if prediction == "PHISHING" else "Low"
    scan = Scan(
        user_id=current_user.id,
        scan_type=ScanTypeEnum.IMAGE,
        input_value=Path(file.filename or "uploaded-image").name,
        image_prediction=prediction,
        final_prediction=prediction,
        image_confidence=str(round(confidence * 100, 2)),
        risk_level=risk_level,
    )
    db.add(scan)
    db.flush()
    db.add(ScanDetail(
        scan_id=scan.id,
        suspicious_indicators=[],
        model_version=model_version,
        explanation=f"Screenshot classifier predicted {prediction.lower()}.",
    ))
    db.commit()
    db.refresh(scan)
    return {
        "scan_id": scan.id,
        "prediction": prediction,
        "confidence": confidence,
        "risk_level": risk_level,
        "details": {"model_version": model_version},
        "timestamp": scan.created_at,
    }
