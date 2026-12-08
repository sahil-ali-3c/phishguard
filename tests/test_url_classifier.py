import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base
from backend.app.models import Scan, ScanDetail, User
from backend.app.routers.url_scanner import scan_url
from backend.app.schemas import URLScanRequest
from backend.app.services.ml import url_classifier
from training.train_url_model import split_by_host


class FakeModel:
    def predict_proba(self, features):
        return [[0.08, 0.92]]


class URLClassifierTests(unittest.TestCase):
    def test_extracts_features_for_scheme_less_ip_url(self):
        features = url_classifier.extract_url_features("192.168.1.1:8080/login?user=a")

        self.assertEqual(features["has_ip_address"], 1)
        self.assertEqual(features["has_port"], 1)
        self.assertEqual(features["is_https"], 1)
        self.assertEqual(features["suspicious_token_count"], 1)

    def test_extracts_extended_lexical_and_brand_features(self):
        features = url_classifier.extract_url_features("https://paypal.verify-login.xyz/account//redirect")
        frame = url_classifier.build_feature_frame(["//www.plantuml.com/plantuml/png/abc"])

        self.assertEqual(features["suspicious_tld"], 1)
        self.assertEqual(features["brand_in_subdomain"], 1)
        self.assertEqual(features["has_double_slash_redirect"], 1)
        self.assertEqual(frame.iloc[0]["host"], "www.plantuml.com")
        self.assertEqual(frame.iloc[0]["path_query"], "/plantuml/png/abc")

    def test_uses_trained_model_when_artifact_exists(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "url-model.joblib"
            model_path.touch()
            with (
                patch.object(url_classifier.settings, "URL_CLASSIFIER_MODEL", str(model_path)),
                patch.object(url_classifier, "_load_model", return_value=FakeModel()),
            ):
                result = url_classifier.classify_url("https://example.com")

        self.assertEqual(result[:4], ("PHISHING", 0.92, 0.92, url_classifier.MODEL_VERSION))

    def test_uses_existing_rule_fallback_when_model_is_missing(self):
        with (
            patch.object(
                url_classifier.settings,
                "URL_CLASSIFIER_MODEL",
                "missing-url-classifier.joblib",
            ),
            patch.object(url_classifier, "_load_model") as load_model,
        ):
            result = url_classifier.classify_url("https://example.com")
            double_slash_result = url_classifier.classify_url("https://example.com//redirect")

        load_model.assert_not_called()
        self.assertEqual(result[:4], ("LEGITIMATE", 0.05, 0.05, "heuristic-v1"))
        self.assertNotIn("Suspicious token: //", result[4])
        self.assertIn("Suspicious token: //", double_slash_result[4])

    def test_validation_split_keeps_hosts_disjoint(self):
        samples = [
            (f"https://{'phish' if label else 'safe'}-{index}.example/path", label)
            for label in (0, 1)
            for index in range(20)
        ]

        training, validation = split_by_host(samples)

        training_hosts = {url.split("/")[2] for url, _ in training}
        validation_hosts = {url.split("/")[2] for url, _ in validation}
        self.assertFalse(training_hosts & validation_hosts)
        self.assertEqual({label for _, label in training}, {0, 1})
        self.assertEqual({label for _, label in validation}, {0, 1})

    def test_url_endpoint_returns_model_version_and_persists_scan(self):
        engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(engine)
        db = sessionmaker(bind=engine)()
        user = User(full_name="URL Test", email="url-test@example.com", password_hash="unused")
        db.add(user)
        db.commit()
        try:
            with patch(
                "backend.app.routers.url_scanner.classify_url",
                return_value=("PHISHING", 0.91, 0.91, url_classifier.MODEL_VERSION, ["Suspicious token: login"]),
            ):
                result = scan_url(URLScanRequest(url="https://login.example"), user, db)

            self.assertEqual(result["prediction"], "PHISHING")
            self.assertEqual(result["confidence"], 0.91)
            self.assertEqual(result["details"]["model_version"], url_classifier.MODEL_VERSION)
            scan = db.query(Scan).one()
            self.assertEqual(scan.risk_level, "High")
            self.assertEqual(db.query(ScanDetail).one().model_version, url_classifier.MODEL_VERSION)
        finally:
            db.close()
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
