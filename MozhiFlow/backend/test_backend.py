import os
import sys
import unittest
from fastapi.testclient import TestClient

# Ensure app is in python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.database import init_db, engine, Base, SessionLocal, User, ConversionHistory
from app.transliteration import transliterate_word, transliterate_text
from app.correction import correct_word, correct_text, levenshtein_distance
from app.auth import hash_password, verify_password
from app.main import app

class TestMozhiFlow(unittest.TestCase):
    
    @classmethod
    def setUpClass(cls):
        # Override DATABASE_URL to a clean local file/memory database for test safety
        os.environ["DATABASE_URL"] = "sqlite:///./test_mozhiflow.db"
        init_db()
        cls.client = TestClient(app)
        cls.db = SessionLocal()

    @classmethod
    def tearDownClass(cls):
        cls.db.close()
        # Clean up database tables and connection
        Base.metadata.drop_all(bind=engine)
        if os.path.exists("test_mozhiflow.db"):
            try:
                os.remove("test_mozhiflow.db")
            except Exception:
                pass
            
    def setUp(self):
        # Clear database records between tests
        self.db.query(ConversionHistory).delete()
        self.db.query(User).delete()
        self.db.commit()

    # 1. Phonetic Transliteration Engine Tests
    def test_phonetic_transliteration(self):
        self.assertEqual(transliterate_word("ka"), "க")
        self.assertEqual(transliterate_word("kaa"), "கா")
        self.assertEqual(transliterate_word("ki"), "கி")
        self.assertEqual(transliterate_word("kee"), "கீ")
        self.assertEqual(transliterate_word("ku"), "கு")
        self.assertEqual(transliterate_word("koo"), "கூ")
        self.assertEqual(transliterate_word("vanakkam"), "வனக்கம்") # pure phonetic approximation before spellcheck

    # 2. AI Spelling Correction & Dictionary Mapping Tests
    def test_dictionary_and_distance_correction(self):
        # Dictionary mappings
        self.assertEqual(correct_word("epdi"), "எப்படி")
        self.assertEqual(correct_word("vanakkam"), "வணக்கம்")
        self.assertEqual(correct_word("nalla"), "நல்ல")
        
        # Levenshtein distance check (edit distance from 'koodu' or similar Tamil vocab words)
        dist = levenshtein_distance("வணக்கம்", "வனக்கம்")
        self.assertEqual(dist, 1) # 'ண' vs 'ன'

        # Full sentence correct text
        sentence = "vanakkam epdi irukenga"
        corrected = correct_text(sentence)
        self.assertEqual(corrected, "வணக்கம் எப்படி இருக்கிறீர்கள்")

    # 3. Cryptography & Authentication Logic Tests
    def test_password_hashing(self):
        password = "my_secure_password"
        hashed = hash_password(password)
        self.assertTrue(verify_password(password, hashed))
        self.assertFalse(verify_password("wrong_password", hashed))

    # 4. FastAPI API Endpoints Integration Tests
    def test_api_auth_and_history(self):
        # Register a test user
        register_payload = {"username": "tester", "password": "testpassword"}
        res = self.client.post("/auth/register", data=register_payload)
        self.assertEqual(res.status_code, 201)
        self.assertEqual(res.json()["message"], "User registered successfully")

        # Duplicate register should fail
        res_dup = self.client.post("/auth/register", data=register_payload)
        self.assertEqual(res_dup.status_code, 400)

        # Login and obtain JWT
        login_res = self.client.post("/auth/login", data=register_payload)
        self.assertEqual(login_res.status_code, 200)
        token = login_res.json()["access_token"]
        self.assertTrue(len(token) > 10)

        # Convert text as guest (offline / sandbox)
        guest_res = self.client.post("/transliterate/text", data={"text": "nalla iruken"})
        self.assertEqual(guest_res.status_code, 200)
        self.assertEqual(guest_res.json()["output"], "நல்ல இருக்கிறேன்")
        self.assertFalse(guest_res.json()["saved_to_history"])

        # Convert text as logged in user (saving to history)
        auth_headers = {"Authorization": f"Bearer {token}"}
        user_res = self.client.post("/transliterate/text", data={"text": "vanakkam epdi iruken"}, headers=auth_headers)
        self.assertEqual(user_res.status_code, 200)
        self.assertTrue(user_res.json()["saved_to_history"])

        # Get history list
        history_res = self.client.get("/history", headers=auth_headers)
        self.assertEqual(history_res.status_code, 200)
        history_list = history_res.json()
        self.assertEqual(len(history_list), 1)
        self.assertEqual(history_list[0]["input_tanglish"], "vanakkam epdi iruken")
        self.assertEqual(history_list[0]["output_tamil"], "வணக்கம் எப்படி இருக்கிறேன்")
        
        # Delete history item
        item_id = history_list[0]["id"]
        del_res = self.client.delete(f"/history/{item_id}", headers=auth_headers)
        self.assertEqual(del_res.status_code, 200)
        
        # Verify history is empty
        history_res2 = self.client.get("/history", headers=auth_headers)
        self.assertEqual(len(history_res2.json()), 0)

if __name__ == "__main__":
    unittest.main()
