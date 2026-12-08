import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base, engine as app_engine, get_db
from backend.app.dependencies import get_current_user
from backend.app.main import app
from backend.app.models import Scan, ScanDetail, ScanFeedback, User


class ScanHistoryTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(self.engine)
        session_factory = sessionmaker(bind=self.engine)
        self.db = session_factory()
        self.user = User(full_name="History User", email="history@example.com", password_hash="unused")
        self.other_user = User(full_name="Other User", email="other@example.com", password_hash="unused")
        self.db.add_all([self.user, self.other_user])
        self.db.commit()
        self.db.refresh(self.user)
        self.db.refresh(self.other_user)
        self.active_user = self.user

        app.dependency_overrides[get_current_user] = lambda: self.active_user

        def override_db():
            yield self.db

        app.dependency_overrides[get_db] = override_db

    def tearDown(self):
        app.dependency_overrides.clear()
        self.db.close()
        self.engine.dispose()
        app_engine.dispose()

    def test_saves_and_lists_both_url_and_image_history(self):
        image = Image.new("RGB", (200, 120), color="white")
        buf = io.BytesIO()
        image.save(buf, format="PNG")

        with (
            patch.object(app.router, "on_startup", []),
            patch(
                "backend.app.routers.url_scanner.classify_url",
                return_value=("PHISHING", 0.92, 0.92, "phishing-url-hybrid-v2", ["Suspicious token: login"]),
            ),
            patch(
                "backend.app.routers.image_scanner.classify_image",
                return_value=("LEGITIMATE", 0.88, "efficientnetb0-v1"),
            ),
            TestClient(app) as client,
        ):
            url_resp = client.post("/api/scan/url", json={"url": "https://login.example.com"})
            self.assertEqual(url_resp.status_code, 200)
            url_scan_id = url_resp.json()["scan_id"]

            img_resp = client.post(
                "/api/scan/image",
                files={"file": ("portal.png", buf.getvalue(), "image/png")},
            )
            self.assertEqual(img_resp.status_code, 200)
            img_scan_id = img_resp.json()["scan_id"]

            all_history = client.get("/api/history")
            self.assertEqual(all_history.status_code, 200)
            items = all_history.json()
            self.assertEqual(len(items), 2)
            self.assertEqual([item["id"] for item in items], [img_scan_id, url_scan_id])

            self.assertEqual(items[0]["scan_type"], "IMAGE")
            self.assertEqual(items[0]["input_value"], "portal.png")
            self.assertEqual(items[0]["prediction"], "LEGITIMATE")
            self.assertEqual(items[0]["confidence"], 88.0)
            self.assertEqual(items[0]["model_version"], "efficientnetb0-v1")

            self.assertEqual(items[1]["scan_type"], "URL")
            self.assertEqual(items[1]["input_value"], "https://login.example.com")
            self.assertEqual(items[1]["prediction"], "PHISHING")
            self.assertEqual(items[1]["confidence"], 92.0)
            self.assertEqual(items[1]["indicators"], ["Suspicious token: login"])
            self.assertIsNone(items[1]["feedback"])

            # Submit feedback flipping a false positive, then confirm the other scan
            fb_wrong = client.post(
                f"/api/history/{url_scan_id}/feedback",
                json={"is_correct": False, "notes": "Legitimate login page"},
            )
            self.assertEqual(fb_wrong.status_code, 200)
            self.assertEqual(fb_wrong.json()["corrected_label"], "LEGITIMATE")

            fb_ok = client.post(
                f"/api/history/{img_scan_id}/feedback",
                json={"is_correct": True},
            )
            self.assertEqual(fb_ok.status_code, 200)
            self.assertEqual(fb_ok.json()["corrected_label"], "LEGITIMATE")

            updated_history = client.get("/api/history").json()
            self.assertEqual(updated_history[1]["feedback"]["corrected_label"], "LEGITIMATE")
            self.assertFalse(updated_history[1]["feedback"]["is_correct"])
            self.assertEqual(self.db.query(ScanFeedback).count(), 2)

            url_only = client.get("/api/history", params={"scan_type": "URL"})
            self.assertEqual(url_only.status_code, 200)
            self.assertEqual([i["scan_type"] for i in url_only.json()], ["URL"])

            img_only = client.get("/api/history", params={"scan_type": "IMAGE"})
            self.assertEqual(img_only.status_code, 200)
            self.assertEqual([i["scan_type"] for i in img_only.json()], ["IMAGE"])

            # User isolation: other user sees nothing and cannot delete this user's scan
            self.active_user = self.other_user
            self.assertEqual(client.get("/api/history").json(), [])
            self.assertEqual(client.delete(f"/api/history/{url_scan_id}").status_code, 404)

            # Owner can delete single scan and clear remaining history
            self.active_user = self.user
            del_resp = client.delete(f"/api/history/{url_scan_id}")
            self.assertEqual(del_resp.status_code, 200)
            self.assertEqual(len(client.get("/api/history").json()), 1)

            clear_resp = client.delete("/api/history")
            self.assertEqual(clear_resp.status_code, 200)
            self.assertEqual(clear_resp.json()["deleted_count"], 1)
            self.assertEqual(client.get("/api/history").json(), [])
            self.assertEqual(self.db.query(Scan).count(), 0)
            self.assertEqual(self.db.query(ScanDetail).count(), 0)
            self.assertEqual(self.db.query(ScanFeedback).count(), 0)


if __name__ == "__main__":
    unittest.main()
