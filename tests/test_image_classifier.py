import io
import unittest
from unittest.mock import patch

import numpy as np
from fastapi import HTTPException
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from fastapi.testclient import TestClient

from backend.app.config import settings
from backend.app.database import Base, engine as app_engine, get_db
from backend.app.dependencies import get_current_user
from backend.app.main import app
from backend.app.models import Scan, User
from backend.app.services.ml import image_classifier


class FakeModel:
    def __init__(self, probability):
        self.probability = probability

    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 224, 224, 3)
        return np.array([[self.probability]])


class ImageClassifierTests(unittest.TestCase):
    def setUp(self):
        self.image = Image.new("RGB", (300, 180), color="white")

    def test_classifies_phishing_probability(self):
        with patch.object(image_classifier, "_load_model", return_value=FakeModel(0.82)):
            self.assertEqual(
                image_classifier.classify_image(self.image),
                ("PHISHING", 0.82, "efficientnetb0-v1"),
            )

    def test_classifies_legitimate_probability(self):
        with patch.object(image_classifier, "_load_model", return_value=FakeModel(0.13)):
            self.assertEqual(
                image_classifier.classify_image(self.image),
                ("LEGITIMATE", 0.87, "efficientnetb0-v1"),
            )

    def test_missing_model_returns_actionable_service_error(self):
        image_classifier._load_model.cache_clear()
        with patch.object(settings, "IMAGE_CLASSIFIER_MODEL", "missing-screenshot-model.keras"):
            with self.assertRaises(HTTPException) as error:
                image_classifier._load_model(settings.IMAGE_CLASSIFIER_MODEL)
        self.assertEqual(error.exception.status_code, 503)

    def test_image_endpoint_classifies_and_saves_scan(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(engine)
        session_factory = sessionmaker(bind=engine)
        db = session_factory()
        user = User(full_name="Image Test", email="image-test@example.com", password_hash="unused")
        db.add(user)
        db.commit()
        app.dependency_overrides[get_current_user] = lambda: user

        def override_db():
            yield db

        app.dependency_overrides[get_db] = override_db
        image_buffer = io.BytesIO()
        self.image.save(image_buffer, format="PNG")
        try:
            with (
                patch.object(app.router, "on_startup", []),
                patch(
                    "backend.app.routers.image_scanner.classify_image",
                    return_value=("PHISHING", 0.91, "efficientnetb0-v1"),
                ),
            ):
                with TestClient(app) as client:
                    response = client.post(
                        "/api/scan/image",
                        files={"file": ("screenshot.png", image_buffer.getvalue(), "image/png")},
                    )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["prediction"], "PHISHING")
            self.assertEqual(response.json()["confidence"], 0.91)
            self.assertEqual(db.query(Scan).one().image_prediction, "PHISHING")
        finally:
            app.dependency_overrides.clear()
            db.close()
            engine.dispose()
            app_engine.dispose()


if __name__ == "__main__":
    unittest.main()
