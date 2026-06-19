import os
from dotenv import load_dotenv

load_dotenv()

# JWT Settings
SECRET_KEY = os.getenv("SECRET_KEY", "mozhiflow_super_secret_key_9f83a2d1e0")
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))

# Database Settings
DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./mozhiflow.db")

# Tesseract Path
# Default Windows installation path, can be overridden via environment variables
TESSERACT_CMD = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
