from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, joinedload

from ..dependencies import get_current_user, get_db
from ..models import Scan, ScanFeedback, ScanTypeEnum
from ..schemas import ScanFeedbackRequest

router = APIRouter()


def _parse_confidence(scan: Scan) -> Optional[float]:
    raw_value = (
        scan.image_confidence
        if scan.scan_type == ScanTypeEnum.IMAGE
        else scan.url_confidence
    ) or scan.url_confidence or scan.image_confidence
    if raw_value is None:
        return None
    try:
        return round(float(raw_value), 2)
    except (TypeError, ValueError):
        return None


def _serialize_scan(scan: Scan) -> dict:
    detail = scan.details[-1] if scan.details else None
    feedback = scan.feedback
    return {
        "id": scan.id,
        "scan_type": scan.scan_type.value,
        "input_value": scan.input_value,
        "prediction": scan.final_prediction,
        "confidence": _parse_confidence(scan),
        "risk_level": scan.risk_level,
        "indicators": (detail.suspicious_indicators or []) if detail else [],
        "model_version": detail.model_version if detail else None,
        "explanation": detail.explanation if detail else None,
        "feedback": (
            {
                "is_correct": feedback.is_correct,
                "corrected_label": feedback.corrected_label,
                "notes": feedback.notes,
                "updated_at": feedback.updated_at,
            }
            if feedback
            else None
        ),
        "created_at": scan.created_at,
    }


@router.get("")
def history(
    scan_type: Optional[ScanTypeEnum] = Query(default=None),
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = (
        db.query(Scan)
        .options(joinedload(Scan.details), joinedload(Scan.feedback))
        .filter(Scan.user_id == current_user.id)
    )
    if scan_type is not None:
        query = query.filter(Scan.scan_type == scan_type)
    scans = query.order_by(Scan.created_at.desc(), Scan.id.desc()).all()
    return [_serialize_scan(scan) for scan in scans]


@router.post("/{scan_id}/feedback")
def submit_feedback(
    scan_id: int,
    payload: ScanFeedbackRequest,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = (
        db.query(Scan)
        .filter(Scan.id == scan_id, Scan.user_id == current_user.id)
        .first()
    )
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan history entry not found")

    predicted = (scan.final_prediction or "LEGITIMATE").upper()
    if payload.is_correct:
        corrected_label = predicted
    else:
        corrected_label = "LEGITIMATE" if predicted == "PHISHING" else "PHISHING"

    feedback = (
        db.query(ScanFeedback)
        .filter(ScanFeedback.scan_id == scan.id)
        .first()
    )
    if feedback is None:
        feedback = ScanFeedback(
            scan_id=scan.id,
            user_id=current_user.id,
            is_correct=payload.is_correct,
            corrected_label=corrected_label,
            notes=payload.notes,
        )
        db.add(feedback)
    else:
        feedback.is_correct = payload.is_correct
        feedback.corrected_label = corrected_label
        feedback.notes = payload.notes

    db.commit()
    db.refresh(feedback)
    return {
        "scan_id": scan.id,
        "is_correct": feedback.is_correct,
        "corrected_label": feedback.corrected_label,
        "notes": feedback.notes,
        "updated_at": feedback.updated_at,
    }


@router.delete("/{scan_id}")
def delete_scan(
    scan_id: int,
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    scan = (
        db.query(Scan)
        .filter(Scan.id == scan_id, Scan.user_id == current_user.id)
        .first()
    )
    if scan is None:
        raise HTTPException(status_code=404, detail="Scan history entry not found")
    db.delete(scan)
    db.commit()
    return {"deleted": True, "id": scan_id}


@router.delete("")
def clear_history(
    scan_type: Optional[ScanTypeEnum] = Query(default=None),
    current_user=Depends(get_current_user),
    db: Session = Depends(get_db),
):
    query = db.query(Scan).filter(Scan.user_id == current_user.id)
    if scan_type is not None:
        query = query.filter(Scan.scan_type == scan_type)
    scans = query.all()
    for scan in scans:
        db.delete(scan)
    db.commit()
    return {"deleted_count": len(scans)}
