import io
import os
import logging
from datetime import timedelta
from typing import Optional
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, Form, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy.orm import Session
from PIL import Image

from app.config import ACCESS_TOKEN_EXPIRE_MINUTES
from app.database import get_db, init_db, User, ConversionHistory
from app.auth import hash_password, verify_password, create_access_token, get_current_user, oauth2_scheme
from app.ocr import perform_ocr
from app.correction import correct_text, get_pipeline_status

logger = logging.getLogger("mozhiflow")

app = FastAPI(title="MozhiFlow API", version="2.0.0")

# Enable CORS for frontend interaction
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize DB and models on startup
@app.on_event("startup")
def on_startup():
    init_db()
    # RNN model loading has been removed as per requirement to only use NNs for correction.

    # Load HF models (non-blocking — can fail gracefully)
    try:
        from app.hf_sequence_model import load_hf_models
        import threading
        threading.Thread(target=load_hf_models, daemon=True).start()
        logger.info("HF model loading started in background thread.")
    except Exception as e:
        logger.warning(f"Could not start HF model loading thread: {e}")

def get_optional_user(authorization: Optional[str] = Header(None), db: Session = Depends(get_db)) -> Optional[User]:
    if not authorization:
        return None
    try:
        token = authorization.split(" ")[1] if "Bearer" in authorization else authorization
        import jwt
        from app.config import SECRET_KEY, ALGORITHM
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if username:
            return db.query(User).filter(User.username == username).first()
    except Exception as e:
        pass
    return None

# ================= AUTH ENDPOINTS =================

@app.post("/auth/register", status_code=status.HTTP_201_CREATED)
def register(username: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.username == username).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username already registered")
    
    hashed = hash_password(password)
    new_user = User(username=username, password_hash=hashed)
    db.add(new_user)
    db.commit()
    return {"message": "User registered successfully"}

@app.post("/auth/login")
def login(username: str = Form(...), password: str = Form(...), db: Session = Depends(get_db)):
    user = db.query(User).filter(User.username == username).first()
    if not user or not verify_password(password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer", "username": user.username}

# ================= TRANSLITERATION ENDPOINTS =================

@app.post("/transliterate/text")
def convert_text_endpoint(
    text: str = Form(...), 
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user)
):
    if not text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
        
    tamil_output = correct_text(text)
    
    # Save to history if logged in
    if user:
        history_item = ConversionHistory(
            user_id=user.id,
            original_image_name=None,
            input_tanglish=text,
            output_tamil=tamil_output
        )
        db.add(history_item)
        db.commit()
        db.refresh(history_item)
        
    return {
        "input": text,
        "output": tamil_output,
        "saved_to_history": user is not None
    }

@app.post("/transliterate/image")
async def convert_image_endpoint(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: Optional[User] = Depends(get_optional_user)
):
    # Read image
    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # 1. OCR (incorporating internal preprocessing)
    tanglish_text = perform_ocr(image, filename=file.filename)
    
    if not tanglish_text.strip():
        raise HTTPException(status_code=400, detail="Could not extract any text from image")
        
    # 2. Transliteration + AI Correction
    tamil_output = correct_text(tanglish_text)
    
    # Save to history if logged in
    if user:
        history_item = ConversionHistory(
            user_id=user.id,
            original_image_name=file.filename,
            input_tanglish=tanglish_text,
            output_tamil=tamil_output
        )
        db.add(history_item)
        db.commit()
        db.refresh(history_item)
        
    return {
        "extracted_tanglish": tanglish_text,
        "output": tamil_output,
        "filename": file.filename,
        "saved_to_history": user is not None
    }

@app.post("/transliterate/suggest")
def suggest_endpoint(text: str = Form(...)):
    """Real-time suggestion endpoint for partial Tanglish input."""
    if not text.strip():
        return {"suggestions": []}
    tamil_output = correct_text(text)
    # Also get next-word predictions if HF is available
    predictions = []
    try:
        from app.hf_sequence_model import predict_next_words, is_hf_loaded
        if is_hf_loaded():
            predictions = predict_next_words(tamil_output, num_suggestions=3)
    except Exception:
        pass
    return {
        "input": text,
        "output": tamil_output,
        "predictions": predictions
    }

# ================= MODEL STATUS ENDPOINT =================

@app.get("/model/status")
def model_status():
    """Check the status of all loaded models."""
    status_info = get_pipeline_status()
    try:
        from app.hf_sequence_model import get_hf_status
        status_info["hf_details"] = get_hf_status()
    except Exception:
        status_info["hf_details"] = {"loaded": False}
    return status_info

# ================= HISTORY ENDPOINTS =================

@app.get("/history")
def get_history(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    history_items = db.query(ConversionHistory).filter(
        ConversionHistory.user_id == current_user.id
    ).order_by(ConversionHistory.timestamp.desc()).all()
    
    return [
        {
            "id": item.id,
            "original_image_name": item.original_image_name,
            "input_tanglish": item.input_tanglish,
            "output_tamil": item.output_tamil,
            "timestamp": item.timestamp.isoformat()
        } for item in history_items
    ]

@app.delete("/history/{item_id}")
def delete_history_item(item_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    item = db.query(ConversionHistory).filter(
        ConversionHistory.id == item_id,
        ConversionHistory.user_id == current_user.id
    ).first()
    
    if not item:
        raise HTTPException(status_code=404, detail="History item not found")
        
    db.delete(item)
    db.commit()
    return {"message": "History item deleted successfully"}

@app.delete("/history")
def clear_history(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    db.query(ConversionHistory).filter(
        ConversionHistory.user_id == current_user.id
    ).delete()
    db.commit()
    return {"message": "All history cleared successfully"}

# ================= FRONTEND SERVING =================

@app.get("/", response_class=HTMLResponse)
def index():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>MozhiFlow — AI Tamil Transliteration Engine</title>
        <meta name="description" content="MozhiFlow converts Tanglish (Tamil in Latin script) to proper Tamil Unicode using advanced RNN and AI models. Type or upload images for instant transliteration.">
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800;900&family=Noto+Sans+Tamil:wght@400;600;700;800&display=swap" rel="stylesheet">
        <style>
            /* ═══════════════════════════════════════════
               DESIGN SYSTEM — MozhiFlow v2
               Golden Amber + Deep Teal + Tamil Culture
            ═══════════════════════════════════════════ */
            :root {
                --bg-primary: #0a0e1a;
                --bg-secondary: #0f1629;
                --bg-card: rgba(15, 22, 41, 0.85);
                --bg-card-hover: rgba(20, 30, 55, 0.95);
                --border: rgba(255, 255, 255, 0.08);
                --border-active: rgba(232, 167, 35, 0.5);
                --text-primary: #f1f3f9;
                --text-secondary: #8b95b0;
                --text-muted: #5a6380;
                --gold: #e8a723;
                --gold-light: #f5c84c;
                --gold-dark: #c48a10;
                --teal: #14b8a6;
                --teal-light: #2dd4bf;
                --teal-dark: #0d9488;
                --purple: #8b5cf6;
                --rose: #f43f5e;
                --gradient-gold: linear-gradient(135deg, #e8a723 0%, #f5c84c 50%, #e8a723 100%);
                --gradient-teal: linear-gradient(135deg, #0d9488 0%, #14b8a6 50%, #2dd4bf 100%);
                --gradient-hero: linear-gradient(135deg, #e8a723 0%, #f59e0b 30%, #14b8a6 70%, #0d9488 100%);
                --gradient-card: linear-gradient(145deg, rgba(232, 167, 35, 0.05) 0%, rgba(20, 184, 166, 0.05) 100%);
                --glow-gold: 0 0 30px rgba(232, 167, 35, 0.25);
                --glow-teal: 0 0 30px rgba(20, 184, 166, 0.25);
                --radius-sm: 8px;
                --radius-md: 14px;
                --radius-lg: 20px;
                --radius-xl: 28px;
                --shadow-card: 0 8px 32px rgba(0, 0, 0, 0.4);
                --shadow-elevated: 0 20px 60px rgba(0, 0, 0, 0.5);
                --transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            }

            * { box-sizing: border-box; margin: 0; padding: 0; }
            
            body {
                font-family: 'Outfit', sans-serif;
                background: var(--bg-primary);
                color: var(--text-primary);
                min-height: 100vh;
                overflow-x: hidden;
            }

            /* ── Animated Background ── */
            body::before {
                content: '';
                position: fixed;
                top: 0; left: 0; width: 100%; height: 100%;
                background:
                    radial-gradient(ellipse 800px 600px at 15% 20%, rgba(232, 167, 35, 0.08) 0%, transparent 60%),
                    radial-gradient(ellipse 600px 500px at 85% 75%, rgba(20, 184, 166, 0.08) 0%, transparent 60%),
                    radial-gradient(ellipse 400px 400px at 50% 50%, rgba(139, 92, 246, 0.04) 0%, transparent 60%);
                pointer-events: none;
                z-index: 0;
                animation: bgPulse 12s ease-in-out infinite alternate;
            }
            @keyframes bgPulse {
                0% { opacity: 0.7; }
                100% { opacity: 1; }
            }

            /* ── Kolam Pattern Overlay ── */
            body::after {
                content: '';
                position: fixed;
                top: 0; left: 0; width: 100%; height: 100%;
                background-image: url("data:image/svg+xml,%3Csvg width='60' height='60' viewBox='0 0 60 60' xmlns='http://www.w3.org/2000/svg'%3E%3Cpath d='M30 5 L35 15 L30 10 L25 15 Z' fill='none' stroke='rgba(232,167,35,0.03)' stroke-width='0.5'/%3E%3Ccircle cx='30' cy='30' r='2' fill='none' stroke='rgba(20,184,166,0.03)' stroke-width='0.5'/%3E%3C/svg%3E");
                pointer-events: none;
                z-index: 0;
            }

            /* ── HEADER ── */
            header {
                position: sticky;
                top: 0;
                z-index: 100;
                padding: 1rem 2rem;
                display: flex;
                justify-content: space-between;
                align-items: center;
                background: rgba(10, 14, 26, 0.75);
                backdrop-filter: blur(20px) saturate(1.5);
                border-bottom: 1px solid var(--border);
            }

            .logo-wrap {
                display: flex;
                align-items: center;
                gap: 1rem;
                position: relative;
                z-index: 1;
            }

            .logo-icon {
                width: 52px; height: 52px;
                background: var(--gradient-gold);
                border-radius: 16px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.6rem;
                font-weight: 900;
                color: #0a0e1a;
                box-shadow: var(--glow-gold);
                animation: logoFloat 3s ease-in-out infinite alternate;
                position: relative;
                overflow: hidden;
            }
            .logo-icon::after {
                content: '';
                position: absolute;
                top: -50%; left: -50%;
                width: 200%; height: 200%;
                background: linear-gradient(45deg, transparent 40%, rgba(255,255,255,0.2) 50%, transparent 60%);
                animation: shimmer 3s ease-in-out infinite;
            }
            @keyframes shimmer {
                0% { transform: translateX(-100%) rotate(45deg); }
                100% { transform: translateX(100%) rotate(45deg); }
            }
            @keyframes logoFloat {
                0% { transform: translateY(0) rotate(0deg); }
                100% { transform: translateY(-3px) rotate(1deg); }
            }

            .logo-text h1 {
                font-size: 1.8rem;
                font-weight: 900;
                background: var(--gradient-hero);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                letter-spacing: 0.5px;
            }
            .logo-text p {
                font-size: 0.8rem;
                color: var(--text-secondary);
                font-weight: 500;
                letter-spacing: 1px;
                text-transform: uppercase;
            }

            .header-right {
                display: flex;
                align-items: center;
                gap: 1rem;
                position: relative;
                z-index: 1;
            }

            .model-indicator {
                display: flex;
                align-items: center;
                gap: 0.5rem;
                padding: 0.4rem 1rem;
                border-radius: 100px;
                background: rgba(20, 184, 166, 0.1);
                border: 1px solid rgba(20, 184, 166, 0.2);
                font-size: 0.78rem;
                font-weight: 600;
                color: var(--teal-light);
            }
            .model-dot {
                width: 8px; height: 8px;
                border-radius: 50%;
                background: var(--teal);
                animation: pulse 2s ease-in-out infinite;
            }
            .model-dot.inactive { background: var(--text-muted); animation: none; }
            @keyframes pulse {
                0%, 100% { opacity: 1; transform: scale(1); }
                50% { opacity: 0.5; transform: scale(0.8); }
            }

            /* ── BUTTONS ── */
            .btn {
                padding: 0.65rem 1.4rem;
                border-radius: var(--radius-md);
                font-weight: 700;
                font-size: 0.95rem;
                cursor: pointer;
                border: none;
                transition: var(--transition);
                font-family: 'Outfit', sans-serif;
                letter-spacing: 0.3px;
                position: relative;
                overflow: hidden;
            }
            .btn::before {
                content: '';
                position: absolute;
                top: 0; left: -100%;
                width: 100%; height: 100%;
                background: linear-gradient(90deg, transparent, rgba(255,255,255,0.1), transparent);
                transition: left 0.5s;
            }
            .btn:hover::before { left: 100%; }

            .btn-gold {
                background: var(--gradient-gold);
                color: #0a0e1a;
                box-shadow: 0 4px 15px rgba(232, 167, 35, 0.3);
            }
            .btn-gold:hover {
                transform: translateY(-2px);
                box-shadow: var(--glow-gold);
            }

            .btn-teal {
                background: var(--gradient-teal);
                color: #0a0e1a;
                box-shadow: 0 4px 15px rgba(20, 184, 166, 0.3);
            }
            .btn-teal:hover {
                transform: translateY(-2px);
                box-shadow: var(--glow-teal);
            }

            .btn-ghost {
                background: transparent;
                border: 1.5px solid var(--border);
                color: var(--text-primary);
            }
            .btn-ghost:hover {
                background: rgba(255, 255, 255, 0.05);
                border-color: var(--gold);
                color: var(--gold);
            }

            .btn-danger {
                background: rgba(244, 63, 94, 0.15);
                border: 1px solid rgba(244, 63, 94, 0.3);
                color: var(--rose);
            }
            .btn-danger:hover {
                background: rgba(244, 63, 94, 0.25);
            }

            .btn-sm { padding: 0.45rem 1rem; font-size: 0.85rem; }

            /* ── MAIN LAYOUT ── */
            .app-container {
                position: relative;
                z-index: 1;
                max-width: 1400px;
                margin: 0 auto;
                padding: 2rem;
            }

            /* ── HERO BANNER ── */
            .hero {
                text-align: center;
                padding: 2.5rem 1.5rem;
                margin-bottom: 2rem;
                position: relative;
            }
            .hero h2 {
                font-size: 2.4rem;
                font-weight: 900;
                margin-bottom: 0.75rem;
                background: var(--gradient-hero);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                line-height: 1.2;
            }
            .hero p {
                font-size: 1.1rem;
                color: var(--text-secondary);
                max-width: 650px;
                margin: 0 auto;
                line-height: 1.6;
            }
            .hero-tamil {
                font-family: 'Noto Sans Tamil', sans-serif;
                font-size: 1.2rem;
                color: var(--gold);
                margin-top: 1rem;
                opacity: 0.8;
                font-weight: 600;
            }

            /* ── TAB NAVIGATION ── */
            .tab-bar {
                display: flex;
                gap: 0.5rem;
                margin-bottom: 2rem;
                background: rgba(15, 22, 41, 0.6);
                border-radius: var(--radius-lg);
                padding: 0.4rem;
                border: 1px solid var(--border);
                backdrop-filter: blur(10px);
                max-width: 550px;
                margin-left: auto;
                margin-right: auto;
            }
            .tab-item {
                flex: 1;
                padding: 0.75rem 1.5rem;
                text-align: center;
                border-radius: var(--radius-md);
                cursor: pointer;
                font-weight: 700;
                font-size: 0.95rem;
                color: var(--text-secondary);
                transition: var(--transition);
                display: flex;
                align-items: center;
                justify-content: center;
                gap: 0.5rem;
            }
            .tab-item:hover { color: var(--text-primary); background: rgba(255,255,255,0.03); }
            .tab-item.active {
                background: var(--gradient-gold);
                color: #0a0e1a;
                box-shadow: 0 4px 15px rgba(232, 167, 35, 0.25);
            }
            .tab-item svg { width: 18px; height: 18px; }

            /* ── CONTENT GRID ── */
            .content-grid {
                display: grid;
                grid-template-columns: 1.6fr 1fr;
                gap: 2rem;
                align-items: start;
            }
            @media (max-width: 968px) {
                .content-grid { grid-template-columns: 1fr; }
            }

            /* ── GLASS CARD ── */
            .glass-card {
                background: var(--bg-card);
                border: 1px solid var(--border);
                border-radius: var(--radius-xl);
                padding: 2rem;
                backdrop-filter: blur(20px) saturate(1.2);
                box-shadow: var(--shadow-card);
                transition: var(--transition);
                position: relative;
                overflow: hidden;
            }
            .glass-card::before {
                content: '';
                position: absolute;
                top: 0; left: 0;
                width: 100%; height: 1px;
                background: linear-gradient(90deg, transparent, rgba(232, 167, 35, 0.3), rgba(20, 184, 166, 0.3), transparent);
            }
            .glass-card:hover {
                border-color: rgba(255, 255, 255, 0.12);
                box-shadow: var(--shadow-elevated);
            }

            .card-header {
                display: flex;
                align-items: center;
                gap: 0.75rem;
                margin-bottom: 1.75rem;
            }
            .card-header-icon {
                width: 40px; height: 40px;
                border-radius: 12px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.2rem;
            }
            .card-header-icon.gold { background: rgba(232, 167, 35, 0.15); color: var(--gold); }
            .card-header-icon.teal { background: rgba(20, 184, 166, 0.15); color: var(--teal); }
            .card-header h3 {
                font-size: 1.25rem;
                font-weight: 800;
            }

            /* ── MODE SELECTOR ── */
            .mode-grid {
                display: grid;
                grid-template-columns: 1fr 1fr;
                gap: 1rem;
                margin-bottom: 1.75rem;
            }
            .mode-option {
                background: rgba(15, 22, 41, 0.5);
                border: 2px solid var(--border);
                border-radius: var(--radius-lg);
                padding: 1.25rem;
                text-align: center;
                cursor: pointer;
                transition: var(--transition);
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 0.6rem;
            }
            .mode-option:hover {
                border-color: rgba(232, 167, 35, 0.3);
                background: rgba(232, 167, 35, 0.03);
                transform: translateY(-2px);
            }
            .mode-option.selected {
                border-color: var(--gold);
                background: rgba(232, 167, 35, 0.08);
                box-shadow: var(--glow-gold);
            }
            .mode-option .mode-icon {
                width: 48px; height: 48px;
                border-radius: 14px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.5rem;
                background: rgba(232, 167, 35, 0.1);
                transition: var(--transition);
            }
            .mode-option.selected .mode-icon {
                background: var(--gradient-gold);
                color: #0a0e1a;
            }
            .mode-option h4 { font-size: 1rem; font-weight: 700; }
            .mode-option p { font-size: 0.82rem; color: var(--text-secondary); line-height: 1.4; }

            /* ── TEXT INPUT ── */
            .input-label {
                display: block;
                font-size: 0.9rem;
                color: var(--text-secondary);
                margin-bottom: 0.6rem;
                font-weight: 600;
                letter-spacing: 0.5px;
                text-transform: uppercase;
            }

            .text-input-wrap {
                position: relative;
                margin-bottom: 1.25rem;
            }

            textarea, input[type="text"], input[type="password"] {
                width: 100%;
                background: rgba(10, 14, 26, 0.7);
                border: 1.5px solid var(--border);
                border-radius: var(--radius-md);
                padding: 1rem 1.2rem;
                color: var(--text-primary);
                font-family: 'Outfit', sans-serif;
                font-size: 1.05rem;
                line-height: 1.6;
                outline: none;
                transition: var(--transition);
                resize: vertical;
            }
            textarea:focus, input[type="text"]:focus, input[type="password"]:focus {
                border-color: var(--gold);
                box-shadow: 0 0 0 3px rgba(232, 167, 35, 0.1);
            }
            textarea { min-height: 130px; }
            textarea::placeholder { color: var(--text-muted); font-style: italic; }

            /* ── LIVE PREVIEW ── */
            .live-preview {
                min-height: 80px;
                background: rgba(20, 184, 166, 0.04);
                border: 1.5px solid rgba(20, 184, 166, 0.15);
                border-radius: var(--radius-md);
                padding: 1rem 1.2rem;
                font-family: 'Noto Sans Tamil', 'Outfit', sans-serif;
                font-size: 1.4rem;
                font-weight: 700;
                color: var(--teal-light);
                line-height: 1.8;
                margin-bottom: 1.25rem;
                transition: var(--transition);
                white-space: pre-wrap;
                word-break: break-word;
            }
            .live-preview.empty {
                color: var(--text-muted);
                font-size: 0.95rem;
                font-weight: 400;
                font-style: italic;
            }

            /* ── DRAG & DROP ZONE ── */
            .upload-zone {
                border: 2px dashed var(--border);
                border-radius: var(--radius-lg);
                padding: 2.5rem 1.5rem;
                text-align: center;
                cursor: pointer;
                transition: var(--transition);
                background: rgba(10, 14, 26, 0.3);
                margin-bottom: 1.25rem;
                position: relative;
                overflow: hidden;
            }
            .upload-zone:hover, .upload-zone.dragover {
                border-color: var(--gold);
                background: rgba(232, 167, 35, 0.03);
            }
            .upload-zone .upload-icon {
                font-size: 3rem;
                margin-bottom: 1rem;
                display: block;
                animation: uploadBounce 2s ease-in-out infinite;
            }
            @keyframes uploadBounce {
                0%, 100% { transform: translateY(0); }
                50% { transform: translateY(-6px); }
            }
            .upload-zone p { color: var(--text-secondary); font-size: 0.95rem; }
            .upload-zone .highlight { color: var(--gold); font-weight: 700; }
            .upload-zone .file-name {
                margin-top: 0.75rem;
                color: var(--teal);
                font-weight: 700;
                font-size: 0.95rem;
            }
            .upload-zone .image-preview {
                max-width: 200px;
                max-height: 150px;
                margin: 1rem auto 0;
                border-radius: var(--radius-sm);
                border: 2px solid var(--border);
                display: none;
            }

            /* ── WORKFLOW STEPS ── */
            .workflow {
                display: flex;
                justify-content: space-between;
                margin: 1.75rem 0;
                position: relative;
            }
            .workflow::before {
                content: '';
                position: absolute;
                top: 22px;
                left: 8%;
                width: 84%;
                height: 2px;
                background: var(--border);
                z-index: 0;
            }
            .workflow-step {
                display: flex;
                flex-direction: column;
                align-items: center;
                z-index: 1;
                width: 20%;
            }
            .step-dot {
                width: 44px; height: 44px;
                border-radius: 50%;
                border: 2.5px solid var(--border);
                background: var(--bg-primary);
                display: flex;
                align-items: center;
                justify-content: center;
                font-weight: 800;
                font-size: 0.85rem;
                color: var(--text-muted);
                transition: var(--transition);
                position: relative;
            }
            .workflow-step.active .step-dot {
                border-color: var(--gold);
                color: #0a0e1a;
                background: var(--gradient-gold);
                box-shadow: var(--glow-gold);
                transform: scale(1.15);
            }
            .workflow-step.done .step-dot {
                border-color: var(--teal);
                color: #fff;
                background: var(--teal);
            }
            .step-text {
                margin-top: 0.6rem;
                font-size: 0.72rem;
                color: var(--text-muted);
                text-align: center;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.5px;
                transition: var(--transition);
            }
            .workflow-step.active .step-text { color: var(--gold); }
            .workflow-step.done .step-text { color: var(--teal); }

            /* ── OUTPUT ── */
            .output-section {
                margin-top: 1.5rem;
                animation: fadeSlideUp 0.5s ease-out;
            }
            @keyframes fadeSlideUp {
                from { opacity: 0; transform: translateY(15px); }
                to { opacity: 1; transform: translateY(0); }
            }

            .output-box {
                min-height: 100px;
                background: linear-gradient(145deg, rgba(20, 184, 166, 0.06) 0%, rgba(232, 167, 35, 0.04) 100%);
                border: 1.5px solid rgba(20, 184, 166, 0.25);
                border-radius: var(--radius-lg);
                padding: 1.5rem;
                font-family: 'Noto Sans Tamil', 'Outfit', sans-serif;
                font-size: 1.8rem;
                font-weight: 800;
                color: var(--teal-light);
                line-height: 2;
                white-space: pre-wrap;
                word-break: break-word;
                box-shadow: inset 0 1px 0 rgba(20, 184, 166, 0.1);
                position: relative;
            }

            .output-actions {
                display: flex;
                gap: 0.6rem;
                justify-content: flex-end;
                margin-top: 1rem;
                flex-wrap: wrap;
            }
            .action-chip {
                display: flex;
                align-items: center;
                gap: 0.4rem;
                padding: 0.5rem 1rem;
                border-radius: 100px;
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid var(--border);
                color: var(--text-secondary);
                font-size: 0.85rem;
                font-weight: 600;
                cursor: pointer;
                transition: var(--transition);
                font-family: 'Outfit', sans-serif;
            }
            .action-chip:hover {
                background: rgba(232, 167, 35, 0.08);
                border-color: var(--gold);
                color: var(--gold);
            }
            .action-chip svg { width: 14px; height: 14px; }

            /* ── OCR EXTRACTED TEXT ── */
            .ocr-block {
                background: rgba(139, 92, 246, 0.05);
                border: 1px solid rgba(139, 92, 246, 0.2);
                border-radius: var(--radius-md);
                padding: 1rem 1.2rem;
                margin-bottom: 1rem;
                font-size: 0.95rem;
                color: var(--text-secondary);
                line-height: 1.5;
            }
            .ocr-block .ocr-label {
                font-size: 0.75rem;
                font-weight: 700;
                text-transform: uppercase;
                color: var(--purple);
                letter-spacing: 1px;
                margin-bottom: 0.4rem;
            }

            /* ── SIDEBAR ── */
            .sidebar { display: flex; flex-direction: column; gap: 2rem; }

            /* ── ABOUT CARD ── */
            .about-features {
                display: flex;
                flex-direction: column;
                gap: 1rem;
            }
            .feature-row {
                display: flex;
                align-items: flex-start;
                gap: 0.75rem;
                padding: 0.75rem;
                border-radius: var(--radius-md);
                background: rgba(255, 255, 255, 0.02);
                transition: var(--transition);
            }
            .feature-row:hover {
                background: rgba(232, 167, 35, 0.04);
            }
            .feature-dot {
                width: 32px; height: 32px;
                min-width: 32px;
                border-radius: 10px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 0.9rem;
            }
            .feature-dot.f1 { background: rgba(232, 167, 35, 0.12); }
            .feature-dot.f2 { background: rgba(20, 184, 166, 0.12); }
            .feature-dot.f3 { background: rgba(139, 92, 246, 0.12); }
            .feature-dot.f4 { background: rgba(244, 63, 94, 0.12); }
            .feature-info h4 { font-size: 0.9rem; font-weight: 700; margin-bottom: 0.15rem; }
            .feature-info p { font-size: 0.8rem; color: var(--text-secondary); line-height: 1.4; }

            /* ── HISTORY ── */
            .history-container {
                max-height: 600px;
                overflow-y: auto;
                display: flex;
                flex-direction: column;
                gap: 1rem;
                padding-right: 0.5rem;
            }
            .history-container::-webkit-scrollbar { width: 4px; }
            .history-container::-webkit-scrollbar-track { background: transparent; }
            .history-container::-webkit-scrollbar-thumb { background: var(--border); border-radius: 4px; }

            .history-card {
                background: rgba(255, 255, 255, 0.02);
                border: 1px solid var(--border);
                border-radius: var(--radius-md);
                padding: 1rem 1.2rem;
                transition: var(--transition);
                position: relative;
            }
            .history-card:hover {
                background: rgba(255, 255, 255, 0.04);
                border-color: rgba(232, 167, 35, 0.2);
            }
            .history-meta {
                display: flex;
                justify-content: space-between;
                align-items: center;
                margin-bottom: 0.6rem;
            }
            .history-badge {
                font-size: 0.7rem;
                font-weight: 700;
                text-transform: uppercase;
                padding: 0.2rem 0.6rem;
                border-radius: 100px;
                letter-spacing: 0.5px;
            }
            .badge-text { background: rgba(232, 167, 35, 0.12); color: var(--gold); }
            .badge-image { background: rgba(139, 92, 246, 0.12); color: var(--purple); }
            .history-date { font-size: 0.78rem; color: var(--text-muted); font-weight: 500; }
            .history-input { font-size: 0.9rem; color: var(--text-secondary); margin-bottom: 0.4rem; line-height: 1.4; }
            .history-output {
                font-family: 'Noto Sans Tamil', 'Outfit', sans-serif;
                font-size: 1.2rem;
                font-weight: 700;
                color: var(--teal-light);
                line-height: 1.5;
            }
            .history-del {
                position: absolute;
                top: 0.75rem; right: 0.75rem;
                background: transparent;
                border: none;
                color: var(--text-muted);
                cursor: pointer;
                font-size: 1.2rem;
                opacity: 0;
                transition: var(--transition);
            }
            .history-card:hover .history-del { opacity: 1; }
            .history-del:hover { color: var(--rose); }

            .empty-state {
                text-align: center;
                padding: 3rem 1rem;
                color: var(--text-muted);
            }
            .empty-state .empty-icon { font-size: 3rem; margin-bottom: 1rem; display: block; }
            .empty-state p { font-size: 0.95rem; line-height: 1.5; }

            /* ── DIALOG (AUTH) ── */
            .dialog-overlay {
                position: fixed;
                top: 0; left: 0;
                width: 100%; height: 100%;
                background: rgba(0, 0, 0, 0.7);
                backdrop-filter: blur(8px);
                z-index: 1000;
                display: flex;
                align-items: center;
                justify-content: center;
                opacity: 0;
                pointer-events: none;
                transition: opacity 0.3s ease;
            }
            .dialog-overlay.open { opacity: 1; pointer-events: auto; }
            .dialog-box {
                background: var(--bg-secondary);
                border: 1px solid var(--border);
                border-radius: var(--radius-xl);
                padding: 2.5rem;
                width: 90%;
                max-width: 420px;
                transform: scale(0.9) translateY(20px);
                transition: transform 0.3s ease;
                position: relative;
            }
            .dialog-overlay.open .dialog-box {
                transform: scale(1) translateY(0);
            }
            .dialog-close {
                position: absolute;
                top: 1rem; right: 1.25rem;
                background: transparent;
                border: none;
                color: var(--text-muted);
                font-size: 1.5rem;
                cursor: pointer;
                transition: var(--transition);
            }
            .dialog-close:hover { color: var(--text-primary); }
            .dialog-box h3 {
                font-size: 1.4rem;
                font-weight: 800;
                margin-bottom: 0.5rem;
                background: var(--gradient-gold);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }
            .dialog-box .dialog-subtitle {
                font-size: 0.9rem;
                color: var(--text-secondary);
                margin-bottom: 1.75rem;
            }
            .form-group {
                margin-bottom: 1.25rem;
            }
            .form-group label {
                display: block;
                font-size: 0.85rem;
                font-weight: 600;
                color: var(--text-secondary);
                margin-bottom: 0.4rem;
            }

            /* ── TOAST ── */
            .toast-container {
                position: fixed;
                bottom: 2rem; right: 2rem;
                z-index: 2000;
                display: flex;
                flex-direction: column;
                gap: 0.5rem;
            }
            .toast-msg {
                padding: 0.85rem 1.5rem;
                border-radius: var(--radius-md);
                font-weight: 700;
                font-size: 0.9rem;
                box-shadow: 0 8px 30px rgba(0,0,0,0.4);
                animation: toastIn 0.4s ease-out;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }
            .toast-success {
                background: var(--teal);
                color: #0a0e1a;
            }
            .toast-error {
                background: var(--rose);
                color: white;
            }
            @keyframes toastIn {
                from { opacity: 0; transform: translateY(20px) scale(0.95); }
                to { opacity: 1; transform: translateY(0) scale(1); }
            }
            @keyframes toastOut {
                from { opacity: 1; transform: translateY(0); }
                to { opacity: 0; transform: translateY(-10px); }
            }

            /* ── LOADING SPINNER ── */
            .spinner {
                display: inline-block;
                width: 18px; height: 18px;
                border: 2.5px solid rgba(255,255,255,0.2);
                border-top-color: var(--gold);
                border-radius: 50%;
                animation: spin 0.7s linear infinite;
                margin-right: 0.5rem;
            }
            @keyframes spin { to { transform: rotate(360deg); } }

            /* ── RESPONSIVE ── */
            @media (max-width: 768px) {
                header { padding: 0.75rem 1rem; }
                .logo-text h1 { font-size: 1.3rem; }
                .logo-text p { display: none; }
                .app-container { padding: 1rem; }
                .hero h2 { font-size: 1.6rem; }
                .hero p { font-size: 0.9rem; }
                .mode-grid { grid-template-columns: 1fr; }
                .tab-bar { max-width: 100%; }
                .output-box { font-size: 1.4rem; }
                .model-indicator span { display: none; }
            }
        </style>
    </head>
    <body>
        <header>
            <div class="logo-wrap">
                <div class="logo-icon">ம</div>
                <div class="logo-text">
                    <h1>MozhiFlow</h1>
                    <p>AI Transliteration Engine</p>
                </div>
            </div>
            <div class="header-right">
                <div class="model-indicator" id="modelStatus">
                    <div class="model-dot" id="modelDot"></div>
                    <span>AI Engine</span>
                </div>
                <div id="authSection">
                    <button class="btn btn-ghost btn-sm" onclick="openAuth('login')">Login</button>
                    <button class="btn btn-gold btn-sm" onclick="openAuth('register')">Register</button>
                </div>
            </div>
        </header>

        <div class="app-container">
            <!-- Hero Banner -->
            <div class="hero">
                <h2>Tanglish to Tamil, Instantly</h2>
                <p>Type in Tanglish or upload an image — our RNN-powered AI engine converts your text to beautiful Tamil Unicode in real time.</p>
                <div class="hero-tamil">தமிழில் எழுதுங்கள் — மொழிப்பாய்வு</div>
            </div>

            <!-- Tab Navigation -->
            <div class="tab-bar">
                <div class="tab-item active" id="tabTransliterate" onclick="switchMainTab('transliterate')">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>
                    Transliterate
                </div>
                <div class="tab-item" id="tabHistory" onclick="switchMainTab('history')">
                    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>
                    History
                </div>
            </div>

            <!-- ═══ TRANSLITERATE VIEW ═══ -->
            <div id="viewTransliterate">
                <div class="content-grid">
                    <div class="main-panel">
                        <div class="glass-card">
                            <div class="card-header">
                                <div class="card-header-icon gold">⌨</div>
                                <h3>Input Mode</h3>
                            </div>

                            <!-- Mode Selector -->
                            <div class="mode-grid">
                                <div class="mode-option selected" id="modeText" onclick="selectMode('text')">
                                    <div class="mode-icon">✍️</div>
                                    <h4>Type Tanglish</h4>
                                    <p>Live phonetic typing with real-time Tamil preview</p>
                                </div>
                                <div class="mode-option" id="modeImage" onclick="selectMode('image')">
                                    <div class="mode-icon">📷</div>
                                    <h4>Upload Image</h4>
                                    <p>OCR scan from handwritten or printed documents</p>
                                </div>
                            </div>

                            <!-- Text Input Mode -->
                            <div id="textPanel">
                                <label class="input-label">Type your Tanglish here</label>
                                <div class="text-input-wrap">
                                    <textarea id="tanglishInput" placeholder='Try: "vanakkam! epdi irukeenga? nan nalla iruken..."' oninput="onLiveType()"></textarea>
                                </div>
                                <label class="input-label">Live Tamil Preview</label>
                                <div class="live-preview empty" id="livePreview">Start typing above to see real-time Tamil transliteration...</div>
                                <button class="btn btn-gold" onclick="convertText()" style="width:100%;" id="convertTextBtn">
                                    ✨ Transliterate & Correct
                                </button>
                            </div>

                            <!-- Image Input Mode -->
                            <div id="imagePanel" style="display:none;">
                                <label class="input-label">Upload Document</label>
                                <div class="upload-zone" id="dropZone" onclick="document.getElementById('fileInput').click()">
                                    <span class="upload-icon">📤</span>
                                    <p>Drag and drop your image here, or <span class="highlight">browse files</span></p>
                                    <p style="font-size:0.8rem; margin-top:0.5rem; color:var(--text-muted);">Supports JPG, PNG, BMP — handwritten or printed Tanglish text</p>
                                    <input type="file" id="fileInput" accept="image/*" style="display:none;" onchange="onFileSelect(event)">
                                    <div class="file-name" id="fileName"></div>
                                    <img class="image-preview" id="imagePreview" alt="Preview">
                                </div>
                                <button class="btn btn-gold" onclick="convertImage()" style="width:100%;" id="convertImageBtn">
                                    🔍 Process Document
                                </button>
                            </div>

                            <!-- Workflow Progress -->
                            <div class="workflow" id="workflowBar" style="display:none;">
                                <div class="workflow-step" id="ws1">
                                    <div class="step-dot">1</div>
                                    <div class="step-text">Preprocess</div>
                                </div>
                                <div class="workflow-step" id="ws2">
                                    <div class="step-dot">2</div>
                                    <div class="step-text">OCR</div>
                                </div>
                                <div class="workflow-step" id="ws3">
                                    <div class="step-dot">3</div>
                                    <div class="step-text">RNN Model</div>
                                </div>
                                <div class="workflow-step" id="ws4">
                                    <div class="step-dot">4</div>
                                    <div class="step-text">AI Refine</div>
                                </div>
                            </div>

                            <!-- Output Section -->
                            <div class="output-section" id="outputSection" style="display:none;">
                                <div id="ocrBlock" style="display:none;">
                                    <div class="ocr-block">
                                        <div class="ocr-label">📝 OCR Extracted Text</div>
                                        <div id="ocrText"></div>
                                    </div>
                                </div>
                                <label class="input-label" style="color:var(--teal);">✅ Tamil Unicode Output</label>
                                <div class="output-box" id="tamilOutput"></div>
                                <div class="output-actions">
                                    <button class="action-chip" onclick="copyOutput()">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
                                        Copy
                                    </button>
                                    <button class="action-chip" onclick="downloadOutput()">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
                                        Download
                                    </button>
                                    <button class="action-chip" onclick="clearAll()">
                                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/></svg>
                                        Clear
                                    </button>
                                </div>
                            </div>
                        </div>
                    </div>

                    <!-- Sidebar -->
                    <div class="sidebar">
                        <div class="glass-card">
                            <div class="card-header">
                                <div class="card-header-icon teal">🧠</div>
                                <h3>How It Works</h3>
                            </div>
                            <div class="about-features">
                                <div class="feature-row">
                                    <div class="feature-dot f1">📝</div>
                                    <div class="feature-info">
                                        <h4>Smart Dictionary</h4>
                                        <p>Instant lookup of 100+ common Tanglish words with accurate Tamil mappings</p>
                                    </div>
                                </div>
                                <div class="feature-row">
                                    <div class="feature-dot f2">🤖</div>
                                    <div class="feature-info">
                                        <h4>RNN Seq2Seq Model</h4>
                                        <p>Character-level neural network trained on 68K+ transliteration pairs</p>
                                    </div>
                                </div>
                                <div class="feature-row">
                                    <div class="feature-dot f3">🔮</div>
                                    <div class="feature-info">
                                        <h4>HuggingFace AI</h4>
                                        <p>Transformer-based refinement for contextually meaningful Tamil text</p>
                                    </div>
                                </div>
                                <div class="feature-row">
                                    <div class="feature-dot f4">📷</div>
                                    <div class="feature-info">
                                        <h4>OCR Detection</h4>
                                        <p>Scan handwritten or printed documents with image preprocessing & Tesseract OCR</p>
                                    </div>
                                </div>
                            </div>
                        </div>

                        <div class="glass-card">
                            <div class="card-header">
                                <div class="card-header-icon gold">💡</div>
                                <h3>Try These</h3>
                            </div>
                            <div style="display:flex;flex-direction:column;gap:0.6rem;">
                                <button class="btn btn-ghost btn-sm" onclick="tryExample('vanakkam! epdi irukeenga?')" style="text-align:left;justify-content:flex-start;">vanakkam! epdi irukeenga?</button>
                                <button class="btn btn-ghost btn-sm" onclick="tryExample('nan nalla iruken thozha')" style="text-align:left;justify-content:flex-start;">nan nalla iruken thozha</button>
                                <button class="btn btn-ghost btn-sm" onclick="tryExample('tamil ezhuthu romba azhagu')" style="text-align:left;justify-content:flex-start;">tamil ezhuthu romba azhagu</button>
                                <button class="btn btn-ghost btn-sm" onclick="tryExample('mozhiflow super ah velai seiyuthu')" style="text-align:left;justify-content:flex-start;">mozhiflow super ah velai seiyuthu</button>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- ═══ HISTORY VIEW ═══ -->
            <div id="viewHistory" style="display:none;">
                <div class="glass-card" style="max-width:900px;margin:0 auto;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:1.5rem;">
                        <div class="card-header" style="margin-bottom:0;">
                            <div class="card-header-icon teal">📋</div>
                            <h3>Conversion History</h3>
                        </div>
                        <button class="btn btn-danger btn-sm" onclick="clearAllHistory()">Clear All</button>
                    </div>
                    <div class="history-container" id="historyList">
                        <div class="empty-state">
                            <span class="empty-icon">📭</span>
                            <p>Loading history...</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Auth Dialog -->
        <div class="dialog-overlay" id="authDialog">
            <div class="dialog-box">
                <button class="dialog-close" onclick="closeAuth()">&times;</button>
                <h3 id="authTitle">Welcome Back</h3>
                <p class="dialog-subtitle" id="authSubtitle">Sign in to sync your transliteration history</p>
                <form id="authForm" onsubmit="submitAuth(event)">
                    <input type="hidden" id="authMode" value="login">
                    <div class="form-group">
                        <label>Username</label>
                        <input type="text" id="authUser" required placeholder="Enter username">
                    </div>
                    <div class="form-group">
                        <label>Password</label>
                        <input type="password" id="authPass" required placeholder="Enter password">
                    </div>
                    <button class="btn btn-gold" type="submit" style="width:100%;margin-top:0.5rem;" id="authBtn">Sign In</button>
                </form>
            </div>
        </div>

        <!-- Toast Container -->
        <div class="toast-container" id="toastContainer"></div>

        <script>
            // ══════════════════════════════════════════
            // STATE
            // ══════════════════════════════════════════
            let token = localStorage.getItem('mf_token') || '';
            let username = localStorage.getItem('mf_user') || '';
            let mode = 'text';
            let selectedFile = null;
            let liveTimer = null;

            // Init
            updateAuthUI();
            checkModelStatus();

            // ══════════════════════════════════════════
            // AUTH
            // ══════════════════════════════════════════
            function updateAuthUI() {
                const sec = document.getElementById('authSection');
                if (token) {
                    sec.innerHTML = `
                        <span style="font-weight:600;font-size:0.85rem;color:var(--gold);">👤 ${username}</span>
                        <button class="btn btn-ghost btn-sm" onclick="logout()">Logout</button>
                    `;
                    loadHistory();
                } else {
                    sec.innerHTML = `
                        <button class="btn btn-ghost btn-sm" onclick="openAuth('login')">Login</button>
                        <button class="btn btn-gold btn-sm" onclick="openAuth('register')">Register</button>
                    `;
                }
            }

            function openAuth(m) {
                document.getElementById('authMode').value = m;
                document.getElementById('authTitle').textContent = m === 'login' ? 'Welcome Back' : 'Create Account';
                document.getElementById('authSubtitle').textContent = m === 'login' ? 'Sign in to sync your transliteration history' : 'Register to save your work across sessions';
                document.getElementById('authBtn').textContent = m === 'login' ? 'Sign In' : 'Create Account';
                document.getElementById('authUser').value = '';
                document.getElementById('authPass').value = '';
                document.getElementById('authDialog').classList.add('open');
            }
            function closeAuth() { document.getElementById('authDialog').classList.remove('open'); }

            async function submitAuth(e) {
                e.preventDefault();
                const m = document.getElementById('authMode').value;
                const fd = new FormData();
                fd.append('username', document.getElementById('authUser').value);
                fd.append('password', document.getElementById('authPass').value);

                try {
                    const res = await fetch(m === 'login' ? '/auth/login' : '/auth/register', { method: 'POST', body: fd });
                    const data = await res.json();
                    if (!res.ok) throw new Error(data.detail || 'Auth failed');
                    if (m === 'login') {
                        token = data.access_token;
                        username = data.username;
                        localStorage.setItem('mf_token', token);
                        localStorage.setItem('mf_user', username);
                        toast('Welcome back, ' + username + '!', 'success');
                        closeAuth();
                        updateAuthUI();
                    } else {
                        toast('Account created! Logging in...', 'success');
                        document.getElementById('authMode').value = 'login';
                        submitAuth(e);
                    }
                } catch (err) { toast(err.message, 'error'); }
            }

            function logout() {
                token = ''; username = '';
                localStorage.removeItem('mf_token');
                localStorage.removeItem('mf_user');
                updateAuthUI();
                toast('Logged out', 'success');
            }

            // ══════════════════════════════════════════
            // TABS & MODES
            // ══════════════════════════════════════════
            function switchMainTab(tab) {
                document.getElementById('viewTransliterate').style.display = tab === 'transliterate' ? 'block' : 'none';
                document.getElementById('viewHistory').style.display = tab === 'history' ? 'block' : 'none';
                document.getElementById('tabTransliterate').classList.toggle('active', tab === 'transliterate');
                document.getElementById('tabHistory').classList.toggle('active', tab === 'history');
                if (tab === 'history' && token) loadHistory();
            }

            function selectMode(m) {
                mode = m;
                document.getElementById('modeText').classList.toggle('selected', m === 'text');
                document.getElementById('modeImage').classList.toggle('selected', m === 'image');
                document.getElementById('textPanel').style.display = m === 'text' ? 'block' : 'none';
                document.getElementById('imagePanel').style.display = m === 'image' ? 'block' : 'none';
                document.getElementById('workflowBar').style.display = 'none';
            }

            function tryExample(text) {
                selectMode('text');
                document.getElementById('tanglishInput').value = text;
                onLiveType();
                convertText();
            }

            // ══════════════════════════════════════════
            // LIVE TRANSLITERATION
            // ══════════════════════════════════════════
            function onLiveType() {
                clearTimeout(liveTimer);
                const text = document.getElementById('tanglishInput').value;
                const preview = document.getElementById('livePreview');
                if (!text.trim()) {
                    preview.textContent = 'Start typing above to see real-time Tamil transliteration...';
                    preview.classList.add('empty');
                    return;
                }
                preview.classList.remove('empty');
                // Debounce: wait 300ms after user stops typing
                liveTimer = setTimeout(async () => {
                    try {
                        const fd = new FormData();
                        fd.append('text', text);
                        const res = await fetch('/transliterate/suggest', { method: 'POST', body: fd });
                        const data = await res.json();
                        if (data.output) {
                            preview.textContent = data.output;
                        }
                    } catch (err) {
                        // Fallback: just show the text as-is
                        preview.textContent = text;
                    }
                }, 300);
            }

            // ══════════════════════════════════════════
            // FILE UPLOAD
            // ══════════════════════════════════════════
            function onFileSelect(e) {
                const file = e.target.files[0];
                if (file) {
                    selectedFile = file;
                    document.getElementById('fileName').textContent = '📎 ' + file.name;
                    // Show preview
                    const reader = new FileReader();
                    reader.onload = (ev) => {
                        const img = document.getElementById('imagePreview');
                        img.src = ev.target.result;
                        img.style.display = 'block';
                    };
                    reader.readAsDataURL(file);
                }
            }

            // Drag and drop
            const dz = document.getElementById('dropZone');
            ['dragenter','dragover'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('dragover'); }));
            ['dragleave','drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('dragover'); }));
            dz.addEventListener('drop', e => {
                const file = e.dataTransfer.files[0];
                if (file) {
                    selectedFile = file;
                    document.getElementById('fileName').textContent = '📎 ' + file.name;
                    const reader = new FileReader();
                    reader.onload = (ev) => {
                        const img = document.getElementById('imagePreview');
                        img.src = ev.target.result;
                        img.style.display = 'block';
                    };
                    reader.readAsDataURL(file);
                }
            });

            // ══════════════════════════════════════════
            // WORKFLOW ANIMATION
            // ══════════════════════════════════════════
            function animateWorkflow(hasOCR, cb) {
                const bar = document.getElementById('workflowBar');
                bar.style.display = 'flex';
                const steps = [document.getElementById('ws1'), document.getElementById('ws2'),
                               document.getElementById('ws3'), document.getElementById('ws4')];
                steps.forEach(s => s.className = 'workflow-step');

                if (hasOCR) {
                    steps[0].className = 'workflow-step active';
                    setTimeout(() => {
                        steps[0].className = 'workflow-step done';
                        steps[1].className = 'workflow-step active';
                        setTimeout(() => {
                            steps[1].className = 'workflow-step done';
                            steps[2].className = 'workflow-step active';
                            setTimeout(() => {
                                steps[2].className = 'workflow-step done';
                                steps[3].className = 'workflow-step active';
                                setTimeout(() => {
                                    steps[3].className = 'workflow-step done';
                                    cb();
                                }, 400);
                            }, 400);
                        }, 500);
                    }, 400);
                } else {
                    steps[0].className = 'workflow-step done';
                    steps[1].className = 'workflow-step done';
                    steps[2].className = 'workflow-step active';
                    setTimeout(() => {
                        steps[2].className = 'workflow-step done';
                        steps[3].className = 'workflow-step active';
                        setTimeout(() => {
                            steps[3].className = 'workflow-step done';
                            cb();
                        }, 400);
                    }, 400);
                }
            }

            // ══════════════════════════════════════════
            // CONVERT TEXT
            // ══════════════════════════════════════════
            async function convertText() {
                const text = document.getElementById('tanglishInput').value;
                if (!text.trim()) return toast('Please enter some text', 'error');

                const btn = document.getElementById('convertTextBtn');
                btn.innerHTML = '<span class="spinner"></span> Processing...';
                btn.disabled = true;

                animateWorkflow(false, async () => {
                    const fd = new FormData();
                    fd.append('text', text);
                    const headers = {};
                    if (token) headers['Authorization'] = 'Bearer ' + token;

                    try {
                        const res = await fetch('/transliterate/text', { method: 'POST', headers, body: fd });
                        const data = await res.json();
                        if (!res.ok) throw new Error(data.detail || 'Failed');

                        document.getElementById('outputSection').style.display = 'block';
                        document.getElementById('ocrBlock').style.display = 'none';
                        document.getElementById('tamilOutput').textContent = data.output;
                        if (token) loadHistory();
                    } catch (err) { toast(err.message, 'error'); }
                    finally {
                        btn.innerHTML = '✨ Transliterate & Correct';
                        btn.disabled = false;
                    }
                });
            }

            // ══════════════════════════════════════════
            // CONVERT IMAGE
            // ══════════════════════════════════════════
            async function convertImage() {
                if (!selectedFile) return toast('Please select an image first', 'error');

                const btn = document.getElementById('convertImageBtn');
                btn.innerHTML = '<span class="spinner"></span> Scanning...';
                btn.disabled = true;

                animateWorkflow(true, async () => {
                    const fd = new FormData();
                    fd.append('file', selectedFile);
                    const headers = {};
                    if (token) headers['Authorization'] = 'Bearer ' + token;

                    try {
                        const res = await fetch('/transliterate/image', { method: 'POST', headers, body: fd });
                        const data = await res.json();
                        if (!res.ok) throw new Error(data.detail || 'Failed');

                        document.getElementById('outputSection').style.display = 'block';
                        document.getElementById('ocrBlock').style.display = 'block';
                        document.getElementById('ocrText').textContent = data.extracted_tanglish;
                        document.getElementById('tamilOutput').textContent = data.output;
                        if (token) loadHistory();
                    } catch (err) { toast(err.message, 'error'); }
                    finally {
                        btn.innerHTML = '🔍 Process Document';
                        btn.disabled = false;
                    }
                });
            }

            // ══════════════════════════════════════════
            // OUTPUT ACTIONS
            // ══════════════════════════════════════════
            function copyOutput() {
                const text = document.getElementById('tamilOutput').textContent;
                if (!text) return;
                navigator.clipboard.writeText(text);
                toast('Copied to clipboard!', 'success');
            }
            function downloadOutput() {
                const text = document.getElementById('tamilOutput').textContent;
                if (!text) return;
                const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
                const a = document.createElement('a');
                a.href = URL.createObjectURL(blob);
                a.download = 'mozhiflow_tamil_output.txt';
                document.body.appendChild(a); a.click();
                document.body.removeChild(a);
                toast('Downloaded!', 'success');
            }
            function clearAll() {
                document.getElementById('tamilOutput').textContent = '';
                document.getElementById('tanglishInput').value = '';
                document.getElementById('livePreview').textContent = 'Start typing above to see real-time Tamil transliteration...';
                document.getElementById('livePreview').classList.add('empty');
                document.getElementById('fileName').textContent = '';
                document.getElementById('imagePreview').style.display = 'none';
                selectedFile = null;
                document.getElementById('outputSection').style.display = 'none';
                document.getElementById('workflowBar').style.display = 'none';
            }

            // ══════════════════════════════════════════
            // HISTORY
            // ══════════════════════════════════════════
            async function loadHistory() {
                if (!token) {
                    document.getElementById('historyList').innerHTML = '<div class="empty-state"><span class="empty-icon">🔒</span><p>Please login to view your conversion history.</p></div>';
                    return;
                }
                try {
                    const res = await fetch('/history', { headers: { 'Authorization': 'Bearer ' + token } });
                    const data = await res.json();
                    const list = document.getElementById('historyList');
                    if (!data.length) {
                        list.innerHTML = '<div class="empty-state"><span class="empty-icon">📭</span><p>No conversions yet. Start transliterating to build your history!</p></div>';
                        return;
                    }
                    list.innerHTML = data.map(item => {
                        const date = new Date(item.timestamp).toLocaleString();
                        const isImage = !!item.original_image_name;
                        return `
                            <div class="history-card">
                                <div class="history-meta">
                                    <span class="history-badge ${isImage ? 'badge-image' : 'badge-text'}">${isImage ? '📷 Image' : '✍️ Text'}</span>
                                    <span class="history-date">${date}</span>
                                </div>
                                <div class="history-input">${item.input_tanglish}</div>
                                <div class="history-output">${item.output_tamil}</div>
                                <button class="history-del" onclick="deleteHistory(${item.id})">&times;</button>
                            </div>
                        `;
                    }).join('');
                } catch (err) { console.error(err); }
            }

            async function deleteHistory(id) {
                if (!confirm('Delete this item?')) return;
                try {
                    const res = await fetch('/history/' + id, { method: 'DELETE', headers: { 'Authorization': 'Bearer ' + token } });
                    if (res.ok) { toast('Deleted', 'success'); loadHistory(); }
                } catch (err) { toast('Failed to delete', 'error'); }
            }

            async function clearAllHistory() {
                if (!confirm('Delete ALL history? This cannot be undone.')) return;
                try {
                    const res = await fetch('/history', { method: 'DELETE', headers: { 'Authorization': 'Bearer ' + token } });
                    if (res.ok) { toast('History cleared', 'success'); loadHistory(); }
                } catch (err) { toast('Failed', 'error'); }
            }

            // ══════════════════════════════════════════
            // MODEL STATUS
            // ══════════════════════════════════════════
            async function checkModelStatus() {
                try {
                    const res = await fetch('/model/status');
                    const data = await res.json();
                    const dot = document.getElementById('modelDot');
                    const indicator = document.getElementById('modelStatus');
                    if (data.rnn_available) {
                        dot.classList.remove('inactive');
                        indicator.querySelector('span').textContent = 'RNN Active';
                        indicator.style.borderColor = 'rgba(20, 184, 166, 0.3)';
                    } else {
                        dot.classList.add('inactive');
                        indicator.querySelector('span').textContent = 'Rule-Based';
                        indicator.style.borderColor = 'rgba(90, 99, 128, 0.3)';
                        indicator.style.background = 'rgba(90, 99, 128, 0.1)';
                        indicator.style.color = 'var(--text-muted)';
                    }
                } catch (err) { console.log('Model status check failed'); }
            }

            // ══════════════════════════════════════════
            // TOAST
            // ══════════════════════════════════════════
            function toast(msg, type = 'success') {
                const container = document.getElementById('toastContainer');
                const el = document.createElement('div');
                el.className = 'toast-msg toast-' + type;
                el.innerHTML = (type === 'success' ? '✅' : '❌') + ' ' + msg;
                container.appendChild(el);
                setTimeout(() => {
                    el.style.animation = 'toastOut 0.3s ease forwards';
                    setTimeout(() => el.remove(), 300);
                }, 2500);
            }
        </script>
    </body>
    </html>
    """
    return html_content
