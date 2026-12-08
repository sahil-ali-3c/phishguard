from sqlalchemy import Boolean, Column, Integer, String, DateTime, ForeignKey, Enum, Text, JSON
from sqlalchemy.orm import relationship
from datetime import datetime
from .database import Base
import enum

class ScanTypeEnum(str, enum.Enum):
    URL = "URL"
    IMAGE = "IMAGE"
    COMBINED = "COMBINED"

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(255), nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    scans = relationship("Scan", back_populates="user", cascade="all, delete-orphan")

class Scan(Base):
    __tablename__ = "scans"
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    scan_type = Column(Enum(ScanTypeEnum), nullable=False)
    input_value = Column(Text, nullable=False)  # URL string or image filename
    image_path = Column(String(512), nullable=True)
    url_prediction = Column(String(20), nullable=True)
    image_prediction = Column(String(20), nullable=True)
    final_prediction = Column(String(20), nullable=True)
    url_confidence = Column(String(10), nullable=True)
    image_confidence = Column(String(10), nullable=True)
    risk_level = Column(String(20), nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    user = relationship("User", back_populates="scans")
    details = relationship("ScanDetail", back_populates="scan", cascade="all, delete-orphan")
    feedback = relationship("ScanFeedback", back_populates="scan", uselist=False, cascade="all, delete-orphan")

class ScanDetail(Base):
    __tablename__ = "scan_details"
    id = Column(Integer, primary_key=True, index=True)
    scan_id = Column(Integer, ForeignKey("scans.id", ondelete="CASCADE"), nullable=False)
    suspicious_indicators = Column(JSON, nullable=True)
    model_version = Column(String(50), nullable=True)
    explanation = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    scan = relationship("Scan", back_populates="details")

class ScanFeedback(Base):
    __tablename__ = "scan_feedback"
    id = Column(Integer, primary_key=True, index=True)
    scan_id = Column(Integer, ForeignKey("scans.id", ondelete="CASCADE"), unique=True, nullable=False)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    is_correct = Column(Boolean, nullable=False)
    corrected_label = Column(String(20), nullable=False)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    scan = relationship("Scan", back_populates="feedback")
