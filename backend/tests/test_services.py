import json
import tempfile
import unittest
from pathlib import Path

from app import auth_service, database, prediction_service, security
from app.errors import ApiError
from app.ml_service import get_model

ANSWERS = dict(GenHlth=3, HighBP=1, BMI=28.0, HighChol=0, DiffWalk=0, Age=5,
               HeartDiseaseorAttack=0, PhysHlth=2, Education=5, PhysActivity=1)


class ServiceTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "test.db"
        database.init_db(path)
        self.conn = database.connect(path)

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    def make_user(self, email="Ana@Example.com", name="Ana  Putri"):
        return auth_service.create_user(self.conn, name, email, "password123")

    def save_one(self, user, **changes):
        inputs = {**ANSWERS, **changes}
        return prediction_service.save(self.conn, user["id"], inputs, get_model().predict(inputs))


class SecurityTests(unittest.TestCase):
    def test_password_hash_roundtrip_and_salting(self):
        first, second = security.hash_password("secret-pass"), security.hash_password("secret-pass")
        self.assertNotEqual(first, second)
        self.assertTrue(security.verify_password("secret-pass", first))
        self.assertFalse(security.verify_password("wrong", first))
        self.assertFalse(security.verify_password("x", "garbage"))


class AccountTests(ServiceTestCase):
    def test_signup_normalizes_email_and_name(self):
        user = self.make_user()
        self.assertEqual((user["email"], user["name"]), ("ana@example.com", "Ana Putri"))

    def test_duplicate_email_is_409_regardless_of_case(self):
        self.make_user()
        with self.assertRaises(ApiError) as ctx:
            self.make_user(email="ana@EXAMPLE.com")
        self.assertEqual(ctx.exception.status_code, 409)

    def test_invalid_email_is_422(self):
        for email in ["nope", "a@b", "a b@c.com", ""]:
            with self.subTest(email=email), self.assertRaises(ApiError) as ctx:
                self.make_user(email=email)
            self.assertEqual(ctx.exception.status_code, 422)

    def test_login_ok_and_failures_share_one_message(self):
        self.make_user()
        user = auth_service.authenticate(self.conn, " ANA@example.com ", "password123")
        self.assertEqual(user["name"], "Ana Putri")
        for email, password in [("ana@example.com", "bad-password"), ("nobody@example.com", "password123")]:
            with self.subTest(email=email), self.assertRaises(ApiError) as ctx:
                auth_service.authenticate(self.conn, email, password)
            self.assertEqual(ctx.exception.status_code, 401)
            self.assertEqual(ctx.exception.detail, "Email or password is incorrect.")

    def test_session_lifecycle(self):
        user = self.make_user()
        token = auth_service.create_session(self.conn, user["id"])
        self.assertEqual(auth_service.get_user_by_token(self.conn, token)["email"], "ana@example.com")
        stored_raw = self.conn.execute("SELECT COUNT(*) FROM sessions WHERE token_hash = ?", (token,)).fetchone()[0]
        self.assertEqual(stored_raw, 0)  # the raw token is never stored
        self.assertIsNone(auth_service.get_user_by_token(self.conn, "forged"))
        self.assertIsNone(auth_service.get_user_by_token(self.conn, None))
        auth_service.delete_session(self.conn, token)
        self.assertIsNone(auth_service.get_user_by_token(self.conn, token))

    def test_expired_session_is_rejected(self):
        user = self.make_user()
        token = auth_service.create_session(self.conn, user["id"])
        self.conn.execute("UPDATE sessions SET expires_at = '2000-01-01T00:00:00+00:00'")
        self.conn.commit()
        self.assertIsNone(auth_service.get_user_by_token(self.conn, token))


class PredictionTests(ServiceTestCase):
    def test_dashboard_is_empty_for_new_user(self):
        user = self.make_user()
        self.assertEqual(prediction_service.dashboard(self.conn, user["id"]), {
            "hasResult": False, "latest": None, "changeSincePrevious": None, "trend": [], "total": 0})

    def test_dashboard_history_and_trend(self):
        user = self.make_user()
        first = self.save_one(user, BMI=30.0)
        second = self.save_one(user, BMI=22.0, HighBP=0)

        board = prediction_service.dashboard(self.conn, user["id"])
        self.assertTrue(board["hasResult"])
        self.assertEqual(board["total"], 2)
        self.assertEqual(board["latest"]["id"], second["id"])
        self.assertAlmostEqual(board["changeSincePrevious"], second["riskScore"] - first["riskScore"], delta=0.11)
        self.assertLess(board["changeSincePrevious"], 0)
        self.assertEqual([t["riskScore"] for t in board["trend"]], [first["riskScore"], second["riskScore"]])

        history = prediction_service.list_history(self.conn, user["id"], limit=1)
        self.assertEqual(history["total"], 2)
        self.assertEqual(history["items"][0]["id"], second["id"])  # newest first
        self.assertEqual(set(history["items"][0]), {"id", "createdAt", "riskScore", "confidence", "riskLevel"})

    def test_full_result_roundtrip_and_json(self):
        user = self.make_user()
        saved = self.save_one(user)
        json.dumps(saved)
        self.assertEqual(prediction_service.get(self.conn, user["id"], saved["id"]), saved)

    def test_users_cannot_read_each_others_results(self):
        ana = self.make_user()
        budi = self.make_user(email="budi@example.com", name="Budi")
        saved = self.save_one(ana)
        with self.assertRaises(ApiError) as ctx:
            prediction_service.get(self.conn, budi["id"], saved["id"])
        self.assertEqual(ctx.exception.status_code, 404)
        self.assertEqual(prediction_service.list_history(self.conn, budi["id"], 10)["total"], 0)


if __name__ == "__main__":
    unittest.main()
