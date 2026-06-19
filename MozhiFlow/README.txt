 
================================================================================
                          MOZHIFLOW - README
          Intelligent Tamil Text Transliteration & Correction System
================================================================================

PROJECT OVERVIEW
================================================================================
MozhiFlow is a full-stack web and mobile application designed to provide 
intelligent Tamil text transliteration and spelling correction. It enables users 
to convert English phonetic text into Tamil script and provides smart suggestions 
for text correction using machine learning models.

Application Type: Web & Mobile (Flutter)
Backend: Python (FastAPI)
Frontend: Flutter (Dart)
Database: SQLite
AI/ML Models: PyTorch, Transformers, BERT

================================================================================
TABLE OF CONTENTS
================================================================================
1. Architecture Overview
2. System Components
3. Installation & Setup
4. Running the Application
5. Use Cases
6. Technical Approaches
7. API Endpoints
8. Database Schema
9. ML Models
10. Workflow & Process Flow

================================================================================
1. ARCHITECTURE OVERVIEW
================================================================================

The application follows a Client-Server architecture with the following layers:

┌─────────────────────────────────────────────────────────────┐
│                    FLUTTER FRONTEND                          │
│              (Mobile & Web Application)                      │
└─────────────────────────────────────────────────────────────┘
                            ↓ HTTP/REST API
┌─────────────────────────────────────────────────────────────┐
│                    FASTAPI BACKEND                           │
│                   (REST API Server)                          │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ • Authentication & Authorization (JWT)              │  │
│  │ • Transliteration Engine                            │  │
│  │ • Text Correction & Spell Check                     │  │
│  │ • OCR Processing (Tesseract)                        │  │
│  │ • ML Model Integration                             │  │
│  │ • History Management                               │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            ↓ Data Storage
┌─────────────────────────────────────────────────────────────┐
│                      SQLITE DATABASE                         │
│              (User Data, History, Configurations)            │
└─────────────────────────────────────────────────────────────┘

================================================================================
2. SYSTEM COMPONENTS
================================================================================

2.1 BACKEND COMPONENTS
─────────────────────

A. FastAPI Server (app/main.py)
   - RESTful API endpoints
   - CORS middleware for frontend integration
   - Startup event handlers for model loading
   - Request/response handling

B. Authentication Module (app/auth.py)
   - User registration and login
   - Password hashing (bcrypt)
   - JWT token generation and validation
   - OAuth2 security scheme

C. Database Layer (app/database.py)
   - SQLAlchemy ORM integration
   - User model (username, password hash)
   - ConversionHistory model (tracking user inputs/outputs)
   - Database initialization and session management

D. Transliteration Engine (app/transliteration.py)
   - Phonetic mapping (English to Tamil)
   - Character transliteration
   - Text-level transliteration
   - Dictionary-based mapping

E. Text Correction Module (app/correction.py)
   - Spell checking using Levenshtein distance
   - Context-aware corrections
   - Neural Network-based corrections
   - Fallback correction mechanisms
   - Pipeline status tracking

F. OCR Module (app/ocr.py)
   - Tesseract OCR integration
   - Image processing and text extraction
   - Fallback mode for missing Tesseract
   - Error handling for corrupted images

G. HuggingFace Models Integration (app/hf_sequence_model.py)
   - Pre-trained BERT model loading
   - Multilingual correction suggestions
   - Background model loading thread
   - Fallback for model unavailability

H. RNN Transliteration (app/rnn_transliteration.py)
   - PyTorch RNN model for advanced transliteration
   - Vocabulary management
   - Model inference
   - Sequence-to-sequence learning

I. Configuration Module (app/config.py)
   - API configuration
   - Token expiration settings
   - Database URL
   - Environment variables

2.2 FRONTEND COMPONENTS
──────────────────────

A. main.dart
   - App initialization
   - Navigation setup
   - Theme configuration
   - Root widget definition

B. Authentication Screens (screens/login_screen.dart, register_screen.dart)
   - User login interface
   - User registration interface
   - Form validation
   - Error handling

C. Home Screen (screens/home_screen.dart)
   - Main application interface
   - Text input field for transliteration
   - Image upload for OCR
   - Display transliteration results
   - Suggestions display

D. History Screen (screens/history_screen.dart)
   - View past conversions
   - Delete history items
   - Search functionality
   - Pagination

E. API Service (services/api_service.dart)
   - HTTP client configuration
   - API request methods
   - Response parsing
   - Error handling
   - Token management

================================================================================
3. INSTALLATION & SETUP
================================================================================

3.1 PREREQUISITES
────────────────
- Python 3.8+
- Flutter SDK
- Dart SDK
- Git
- Tesseract OCR (optional, for image processing)

3.2 BACKEND SETUP
────────────────

Step 1: Install Python dependencies
  $ cd MozhiFlow/backend
  $ pip install -r requirements.txt

  Dependencies include:
  - fastapi>=0.110.0
  - uvicorn>=0.28.0
  - sqlalchemy>=2.0.0
  - python-multipart>=0.0.9
  - pillow>=10.2.0
  - pytesseract>=0.3.10
  - bcrypt>=4.1.0
  - pyjwt>=2.8.0
  - python-dotenv>=1.0.1
  - torch>=2.0.0
  - numpy>=1.24.0
  - transformers>=4.35.0
  - sentencepiece>=0.1.99

Step 2: Run database initialization
  $ python -c "from app.database import init_db; init_db()"

Step 3: Start the FastAPI server
  $ uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

3.3 FRONTEND SETUP
──────────────────

Step 1: Install Flutter dependencies
  $ cd MozhiFlow/frontend
  $ flutter pub get

Step 2: Run the Flutter app
  $ flutter run

================================================================================
4. RUNNING THE APPLICATION
================================================================================

QUICK START - BACKEND API
─────────────────────────
Command: cd MozhiFlow/backend && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
API Link: http://localhost:8000

4.1 START BACKEND
────────────────
$ cd MozhiFlow/backend
$ uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

The API will be available at:
- http://localhost:8000 (API base)
- http://localhost:8000/docs (Interactive Swagger UI)
- http://localhost:8000/redoc (ReDoc documentation)

4.2 START FRONTEND
──────────────────
$ cd MozhiFlow/frontend
$ flutter run

Select target device/emulator when prompted.

4.3 VERIFY INSTALLATION
────────────────────
Run backend tests:
$ cd MozhiFlow/backend
$ python test_backend.py

Expected: 4 tests passed

================================================================================
5. USE CASES
================================================================================

5.1 TEXT TRANSLITERATION
────────────────────────
User Input:  "vanakkam"
Process:     Phonetic mapping + ML correction
Output:      "வணக்கம் "
Use Case:    Users can type Tamil using English keyboard

5.2 IMAGE OCR WITH TRANSLITERATION
────────────────────────────────────
User Input:  Image with English text
Process:     OCR extraction + transliteration + correction
Output:      Tamil script of extracted text
Use Case:    Convert printed/handwritten English text to Tamil

5.3 TEXT CORRECTION & SUGGESTIONS
──────────────────────────────────
User Input:  Partially written/misspelled Tamil text
Process:     Spell checking + ML model suggestions
Output:      Corrected text + multiple suggestions
Use Case:    Auto-complete and spelling correction

5.4 CONVERSION HISTORY
──────────────────────
User Action:  View past conversions
Process:      Query database
Output:       List of all previous inputs/outputs
Use Case:     Reference previous conversions

================================================================================
6. TECHNICAL APPROACHES
================================================================================

6.1 TRANSLITERATION APPROACH
────────────────────────────

Method 1: Phonetic Mapping (Lightweight)
  - Hardcoded English-to-Tamil character mapping
  - Fast, deterministic
  - Limited accuracy for complex words
  - Fallback mechanism when ML models fail

Example Mappings:
  ka → க
  kaa → கா
  ki → கி
  kee → கீ
  ku → கு
  koo → கூ

Method 2: RNN-based Sequence-to-Sequence (Deep Learning)
  - PyTorch implementation
  - Encoder-decoder architecture
  - Learned from training dataset
  - Better accuracy for complex transliteration
  - Model: rnn_transliteration_model.pth

Workflow:
  Input: English text sequence
    ↓
  Encoder: Converts input to fixed-size context vector
    ↓
  Decoder: Generates Tamil character sequence
    ↓
  Output: Tamil script

6.2 SPELL CHECKING APPROACH
────────────────────────────

Method 1: Levenshtein Distance
  - Measures minimum edits (insert/delete/replace)
  - Generates candidates with low distance
  - Fast O(n*m) complexity
  - Good for typo detection

Formula: min(distance(word, candidate)) ≤ threshold

Method 2: Neural Network Corrections
  - BERT model (bert-base-multilingual-cased)
  - Handles context-aware corrections
  - Transformer-based attention mechanism
  - Better understanding of Tamil language semantics

Process:
  Input Text
    ↓
  Tokenization
    ↓
  BERT Embedding
    ↓
  Attention Mechanism
    ↓
  Correction Candidates
    ↓
  Scoring & Ranking
    ↓
  Output: Top corrections

6.3 OCR APPROACH
────────────────

Tool: Tesseract OCR
  - Open-source OCR engine
  - Supports multiple languages
  - Trained on standard fonts
  - Preprocessing (grayscale, thresholding)

Pipeline:
  Image Upload
    ↓
  Preprocessing (PIL)
    ↓
  Tesseract OCR (text extraction)
    ↓
  Transliteration (convert to Tamil)
    ↓
  Correction (spell check)
    ↓
  Output: Corrected Tamil text

Fallback: Mock mode if Tesseract not installed

6.4 AUTHENTICATION APPROACH
────────────────────────────

Technology: JWT (JSON Web Tokens)

Process:
  User Registration
    ↓
  Password Hashing (bcrypt)
    ↓
  User saved to database
    ↓
  User Login
    ↓
  Credentials validated
    ↓
  JWT token generated
    ↓
  Token expires after configured time (default: 30 minutes)
    ↓
  Client stores token
    ↓
  Token sent in Authorization header for API requests
    ↓
  Backend validates token on each request

Security:
  - Passwords hashed with bcrypt
  - Tokens signed with secret key
  - Token expiration enforced
  - OAuth2 scheme for automatic bearer token extraction

================================================================================
7. API ENDPOINTS
================================================================================

7.1 AUTHENTICATION ENDPOINTS
────────────────────────────

POST /auth/register
  Request:  {"username": "user123", "password": "SecurePass123!"}
  Response: {"message": "User registered successfully"}
  Purpose:  Create new user account

POST /auth/login
  Request:  {"username": "user123", "password": "SecurePass123!"}
  Response: {"access_token": "jwt_token", "token_type": "bearer"}
  Purpose:  Authenticate user and get JWT token

7.2 TRANSLITERATION ENDPOINTS
──────────────────────────────

POST /transliterate/text
  Request:  {"text": "vanakkam"}
  Response: {"input": "vanakkam", "output": "வனக்கம்", "confidence": 0.92}
  Purpose:  Transliterate English text to Tamil

POST /transliterate/image
  Request:  Form data with image file
  Response: {"extracted_text": "...", "transliterated": "...", "corrections": [...]}
  Purpose:  OCR on image + transliteration + correction

POST /transliterate/suggest
  Request:  {"partial_text": "வன"}
  Response: {"suggestions": ["வனக்கம்", "வனம்", "வனவாசி"]}
  Purpose:  Get ML-powered suggestions

7.3 MODEL & STATUS ENDPOINTS
─────────────────────────────

GET /model/status
  Response: {"bert_loaded": true, "rnn_loaded": false, "status": "ready"}
  Purpose:  Check which models are loaded

7.4 HISTORY ENDPOINTS
──────────────────────

GET /history (requires authentication)
  Response: [
    {"id": 1, "input": "vanakkam", "output": "வணக்கம்", "timestamp": "2024-06-18T10:30:00"},
    {"id": 2, "input": "hello", "output": "ஹெல்லோ", "timestamp": "2024-06-18T10:35:00"}
  ]
  Purpose:  Get all conversion history for user

DELETE /history/{item_id} (requires authentication)
  Response: {"message": "History item deleted"}
  Purpose:  Delete specific history item

7.5 ROOT ENDPOINT
──────────────────

GET /
  Response: {"message": "MozhiFlow API running", "version": "2.0.0"}
  Purpose:  Health check / API status

================================================================================
8. DATABASE SCHEMA
================================================================================

8.1 USER TABLE
──────────────
Column          Type        Constraints
────────────────────────────────────────
id              Integer     Primary Key, Auto-increment
username        String      Unique, Not Null
password_hash   String      Not Null
created_at      DateTime    Default: current timestamp

8.2 CONVERSION_HISTORY TABLE
─────────────────────────────
Column          Type        Constraints
────────────────────────────────────────
id              Integer     Primary Key, Auto-increment
user_id         Integer     Foreign Key → User.id
input_text      String      The original input
output_text     String      The transliterated output
input_type      String      'text', 'image', 'suggestion'
model_used      String      'phonetic', 'rnn', 'bert'
confidence      Float       Confidence score (0-1)
created_at      DateTime    Default: current timestamp

SQL (SQLite):
  CREATE TABLE user (
    id INTEGER PRIMARY KEY,
    username VARCHAR UNIQUE NOT NULL,
    password_hash VARCHAR NOT NULL
  );

  CREATE TABLE conversion_history (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    input_text VARCHAR,
    output_text VARCHAR,
    input_type VARCHAR,
    model_used VARCHAR,
    confidence FLOAT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES user(id)
  );

================================================================================
9. ML MODELS
================================================================================

9.1 RNN TRANSLITERATION MODEL
──────────────────────────────
File: models/rnn_transliteration_model.pth
Type: PyTorch Sequence-to-Sequence model
Architecture: 
  - Encoder: LSTM (256 hidden units)
  - Decoder: LSTM (256 hidden units)
  - Embedding: 128 dimensions
  - Attention: Additive attention mechanism

Input:  English text sequence
Output: Tamil character sequence
Training Data: ta.translit.sampled.train.tsv

9.2 BERT CORRECTION MODEL
──────────────────────────
Model: bert-base-multilingual-cased
Source: HuggingFace
Purpose: Multilingual text understanding and correction
Approach: 
  - Masked language modeling
  - Context-aware token prediction
  - Transformer architecture
  - 110M parameters

Application:
  - Spelling correction
  - Word suggestions
  - Context understanding

9.3 VOCABULARY FILES
─────────────────────
File: models/src_vocab.json
  - Source (English) vocabulary mapping
  - Maps English characters to indices
  - Size: ~100 characters

File: models/tgt_vocab.json
  - Target (Tamil) vocabulary mapping
  - Maps Tamil characters to indices
  - Size: ~250+ Tamil characters

================================================================================
10. WORKFLOW & PROCESS FLOW
================================================================================

10.1 USER REGISTRATION FLOW
─────────────────────────────
User Opens App
  ↓
Clicks "Register"
  ↓
Enters username and password
  ↓
Frontend validates input (non-empty, password strength)
  ↓
Sends POST /auth/register to backend
  ↓
Backend validates uniqueness of username
  ↓
Password hashed using bcrypt
  ↓
User saved to database
  ↓
Response: Success message
  ↓
User redirected to login screen

10.2 USER LOGIN FLOW
─────────────────────
User Enters Credentials
  ↓
Frontend sends POST /auth/login
  ↓
Backend queries user by username
  ↓
Password verified against hash
  ↓
JWT token generated (valid for 30 minutes)
  ↓
Token returned to frontend
  ↓
Token stored in app memory/local storage
  ↓
User redirected to home screen
  ↓
All subsequent requests include token in Authorization header

10.3 TEXT TRANSLITERATION FLOW
───────────────────────────────
User Enters English Text
  ↓
Clicks "Transliterate"
  ↓
Frontend sends POST /transliterate/text with {"text": "vanakkam"}
  ↓
Backend receives request
  ↓
STEP 1: Apply phonetic mapping (fast)
  vanakkam → வணக்கம் (basic mapping)
  ↓
STEP 2: Apply RNN model (if available)
  Takes phonetic output and refines it
  Returns: வணக்கம்
  Confidence: 0.92
  ↓
STEP 3: Apply BERT corrections (if available)
  Checks spelling and context
  Returns: வணக்கம் (confirmed correct)
  ↓
STEP 4: Save to history
  INSERT INTO conversion_history (user_id, input_text, output_text, ...)
  ↓
STEP 5: Return response
  {"input": "vanakkam", "output": "வணக்கம்", "confidence": 0.92}
  ↓
Frontend displays result to user
  ↓
User can copy, share, or continue transliterating

10.4 IMAGE OCR FLOW
────────────────────
User Selects Image
  ↓
Clicks "Upload Image"
  ↓
Frontend sends POST /transliterate/image with file
  ↓
Backend receives image
  ↓
STEP 1: Image preprocessing
  Load image with PIL
  Convert to grayscale
  Apply filters if needed
  ↓
STEP 2: OCR extraction
  Run Tesseract OCR
  Extract text from image
  Example: "Hello World"
  ↓
STEP 3: Transliteration
  Send extracted text to transliteration pipeline
  Result: "ஹெல்லோ வொர்ல்ட்"
  ↓
STEP 4: Correction
  Apply spell checking
  Suggest alternatives if needed
  ↓
STEP 5: Save to history
  ↓
STEP 6: Return response
  {"extracted_text": "Hello World", "transliterated": "ஹெல்லோ வொர்ல்ட்"}
  ↓
Frontend displays image with overlaid text and translation

10.5 TEXT CORRECTION FLOW
──────────────────────────
User Enters Text for Correction
  ↓
Backend receives POST /transliterate/suggest
  ↓
STEP 1: Levenshtein distance check
  Find similar words in dictionary
  Generate candidates
  ↓
STEP 2: BERT model evaluation
  Score each candidate contextually
  Rank by probability
  ↓
STEP 3: Return suggestions
  Top 5 most likely corrections
  With confidence scores
  ↓
Frontend displays dropdown with suggestions
  ↓
User selects suggestion or types alternative
  ↓
Selection saved to history

10.6 HISTORY VIEW FLOW
───────────────────────
User Clicks "History"
  ↓
Frontend sends GET /history with JWT token
  ↓
Backend authenticates token
  ↓
Backend queries conversion_history table for user_id
  ↓
Results sorted by timestamp (newest first)
  ↓
Response: Array of history items
  ↓
Frontend displays paginated list
  ↓
User can:
  - Click to view details
  - Delete individual items (DELETE /history/{id})
  - Search by input/output
  - Clear all history

10.7 MODEL LOADING FLOW
────────────────────────
Application Startup
  ↓
FastAPI startup event triggered
  ↓
Database initialized
  ↓
STEP 1: Try to load HF BERT model
  Model URL: ai4bharat/IndicBERT
  If fails: Fallback to bert-base-multilingual-cased
  ↓
STEP 2: Load in background thread (non-blocking)
  Allows API to start immediately
  ↓
STEP 3: RNN model available at inference time
  Loaded from: models/rnn_transliteration_model.pth
  ↓
STEP 4: Vocab files loaded
  src_vocab.json and tgt_vocab.json
  ↓
Status: Ready for requests
  ↓
All models loaded → Full feature availability
  Partial models loaded → Fallback modes active

================================================================================
FEATURES SUMMARY
================================================================================

✓ User Authentication (Registration & Login)
✓ Text Transliteration (English to Tamil)
✓ Image OCR with Auto-Transliteration
✓ Smart Text Correction & Suggestions
✓ Conversion History with Search
✓ Multi-model ML Pipeline (Phonetic + RNN + BERT)
✓ REST API with Interactive Documentation
✓ Mobile-friendly Flutter Interface
✓ JWT-based Authorization
✓ Responsive Error Handling

================================================================================
TROUBLESHOOTING
================================================================================

Issue: Tesseract not found (OCR in fallback mode)
Solution: Install Tesseract OCR from: https://github.com/UB-Mannheim/tesseract/wiki

Issue: Models fail to load from HuggingFace
Solution: Ensure internet connection, models auto-fallback to lighter alternatives

Issue: Flutter app won't connect to backend
Solution: Ensure backend is running on localhost:8000, check firewall settings

Issue: JWT token expired
Solution: Token expires after 30 minutes, re-login to get new token

Issue: Database locked (SQLite concurrency)
Solution: Ensure only one instance of app running, restart if needed

================================================================================
PERFORMANCE METRICS
================================================================================

Phonetic Transliteration:     < 10ms
RNN Inference:                100-500ms (GPU: 20-100ms)
BERT Inference:               500ms-2s (GPU: 100-300ms)
OCR Processing:               1-5 seconds per image
Database Query (History):     < 50ms
API Response Time:            10-100ms (excluding model inference)

Recommended Hardware:
- CPU: Dual-core minimum
- RAM: 4GB minimum (8GB recommended)
- GPU: CUDA-enabled for faster ML inference (optional)
- Storage: 500MB minimum

================================================================================
FUTURE ENHANCEMENTS
================================================================================

- Support for other Indian languages (Telugu, Kannada, Malayalam)
- Real-time collaborative translation
- Advanced spell checking with context awareness
- Voice input for transliteration
- Export history to PDF/CSV
- User profile customization
- Dark mode UI theme
- Offline mode with cached models
- API rate limiting and usage analytics
- Multi-user collaboration features

================================================================================
SUPPORT & DOCUMENTATION
================================================================================

API Documentation:     http://localhost:8000/docs (when running)
ReDoc:                 http://localhost:8000/redoc
GitHub Issues:         [Your GitHub repository]
Contributing Guide:    See CONTRIBUTING.md
License:               [Your license]

================================================================================
CONCLUSION
================================================================================

MozhiFlow is a comprehensive solution for Tamil text transliteration and 
correction using modern machine learning techniques. The modular architecture 
allows for easy extensions and improvements. The combination of phonetic mapping, 
RNN models, and BERT transformers provides robust and accurate transliteration 
across various input types and use cases.

For questions or issues, please refer to the API documentation or contact 
the development team.

================================================================================
Last Updated: June 18, 2026
Version: 2.0.0
================================================================================
=======
================================================================================
                          MOZHIFLOW - README
          Intelligent Tamil Text Transliteration & Correction System
================================================================================

PROJECT OVERVIEW
================================================================================
MozhiFlow is a full-stack web and mobile application designed to provide 
intelligent Tamil text transliteration and spelling correction. It enables users 
to convert English phonetic text into Tamil script and provides smart suggestions 
for text correction using machine learning models.

Application Type: Web & Mobile (Flutter)
Backend: Python (FastAPI)
Frontend: Flutter (Dart)
Database: SQLite
AI/ML Models: PyTorch, Transformers, BERT

================================================================================
TABLE OF CONTENTS
================================================================================
1. Architecture Overview
2. System Components
3. Installation & Setup
4. Running the Application
5. Use Cases
6. Technical Approaches
7. API Endpoints
8. Database Schema
9. ML Models
10. Workflow & Process Flow

================================================================================
1. ARCHITECTURE OVERVIEW
================================================================================

The application follows a Client-Server architecture with the following layers:

┌─────────────────────────────────────────────────────────────┐
│                    FLUTTER FRONTEND                          │
│              (Mobile & Web Application)                      │
└─────────────────────────────────────────────────────────────┘
                            ↓ HTTP/REST API
┌─────────────────────────────────────────────────────────────┐
│                    FASTAPI BACKEND                           │
│                   (REST API Server)                          │
│  ┌──────────────────────────────────────────────────────┐  │
│  │ • Authentication & Authorization (JWT)              │  │
│  │ • Transliteration Engine                            │  │
│  │ • Text Correction & Spell Check                     │  │
│  │ • OCR Processing (Tesseract)                        │  │
│  │ • ML Model Integration                             │  │
│  │ • History Management                               │  │
│  └──────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
                            ↓ Data Storage
┌─────────────────────────────────────────────────────────────┐
│                      SQLITE DATABASE                         │
│              (User Data, History, Configurations)            │
└─────────────────────────────────────────────────────────────┘

================================================================================
2. SYSTEM COMPONENTS
================================================================================

2.1 BACKEND COMPONENTS
─────────────────────

A. FastAPI Server (app/main.py)
   - RESTful API endpoints
   - CORS middleware for frontend integration
   - Startup event handlers for model loading
   - Request/response handling

B. Authentication Module (app/auth.py)
   - User registration and login
   - Password hashing (bcrypt)
   - JWT token generation and validation
   - OAuth2 security scheme

C. Database Layer (app/database.py)
   - SQLAlchemy ORM integration
   - User model (username, password hash)
   - ConversionHistory model (tracking user inputs/outputs)
   - Database initialization and session management

D. Transliteration Engine (app/transliteration.py)
   - Phonetic mapping (English to Tamil)
   - Character transliteration
   - Text-level transliteration
   - Dictionary-based mapping

E. Text Correction Module (app/correction.py)
   - Spell checking using Levenshtein distance
   - Context-aware corrections
   - Neural Network-based corrections
   - Fallback correction mechanisms
   - Pipeline status tracking

F. OCR Module (app/ocr.py)
   - Tesseract OCR integration
   - Image processing and text extraction
   - Fallback mode for missing Tesseract
   - Error handling for corrupted images

G. HuggingFace Models Integration (app/hf_sequence_model.py)
   - Pre-trained BERT model loading
   - Multilingual correction suggestions
   - Background model loading thread
   - Fallback for model unavailability

H. RNN Transliteration (app/rnn_transliteration.py)
   - PyTorch RNN model for advanced transliteration
   - Vocabulary management
   - Model inference
   - Sequence-to-sequence learning

I. Configuration Module (app/config.py)
   - API configuration
   - Token expiration settings
   - Database URL
   - Environment variables

2.2 FRONTEND COMPONENTS
──────────────────────

A. main.dart
   - App initialization
   - Navigation setup
   - Theme configuration
   - Root widget definition

B. Authentication Screens (screens/login_screen.dart, register_screen.dart)
   - User login interface
   - User registration interface
   - Form validation
   - Error handling

C. Home Screen (screens/home_screen.dart)
   - Main application interface
   - Text input field for transliteration
   - Image upload for OCR
   - Display transliteration results
   - Suggestions display

D. History Screen (screens/history_screen.dart)
   - View past conversions
   - Delete history items
   - Search functionality
   - Pagination

E. API Service (services/api_service.dart)
   - HTTP client configuration
   - API request methods
   - Response parsing
   - Error handling
   - Token management

================================================================================
3. INSTALLATION & SETUP
================================================================================

3.1 PREREQUISITES
────────────────
- Python 3.8+
- Flutter SDK
- Dart SDK
- Git
- Tesseract OCR (optional, for image processing)

3.2 BACKEND SETUP
────────────────

Step 1: Install Python dependencies
  $ cd MozhiFlow/backend
  $ pip install -r requirements.txt

  Dependencies include:
  - fastapi>=0.110.0
  - uvicorn>=0.28.0
  - sqlalchemy>=2.0.0
  - python-multipart>=0.0.9
  - pillow>=10.2.0
  - pytesseract>=0.3.10
  - bcrypt>=4.1.0
  - pyjwt>=2.8.0
  - python-dotenv>=1.0.1
  - torch>=2.0.0
  - numpy>=1.24.0
  - transformers>=4.35.0
  - sentencepiece>=0.1.99

Step 2: Run database initialization
  $ python -c "from app.database import init_db; init_db()"

Step 3: Start the FastAPI server
  $ uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

3.3 FRONTEND SETUP
──────────────────

Step 1: Install Flutter dependencies
  $ cd MozhiFlow/frontend
  $ flutter pub get

Step 2: Run the Flutter app
  $ flutter run

================================================================================
4. RUNNING THE APPLICATION
================================================================================

QUICK START - BACKEND API
─────────────────────────
Command: cd MozhiFlow/backend && python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
API Link: http://localhost:8000

4.1 START BACKEND
────────────────
$ cd MozhiFlow/backend
$ uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

The API will be available at:
- http://localhost:8000 (API base)
- http://localhost:8000/docs (Interactive Swagger UI)
- http://localhost:8000/redoc (ReDoc documentation)

4.2 START FRONTEND
──────────────────
$ cd MozhiFlow/frontend
$ flutter run

Select target device/emulator when prompted.

4.3 VERIFY INSTALLATION
────────────────────
Run backend tests:
$ cd MozhiFlow/backend
$ python test_backend.py

Expected: 4 tests passed

================================================================================
5. USE CASES
================================================================================

5.1 TEXT TRANSLITERATION
────────────────────────
User Input:  "vanakkam"
Process:     Phonetic mapping + ML correction
Output:      "வணக்கம் "
Use Case:    Users can type Tamil using English keyboard

5.2 IMAGE OCR WITH TRANSLITERATION
────────────────────────────────────
User Input:  Image with English text
Process:     OCR extraction + transliteration + correction
Output:      Tamil script of extracted text
Use Case:    Convert printed/handwritten English text to Tamil

5.3 TEXT CORRECTION & SUGGESTIONS
──────────────────────────────────
User Input:  Partially written/misspelled Tamil text
Process:     Spell checking + ML model suggestions
Output:      Corrected text + multiple suggestions
Use Case:    Auto-complete and spelling correction

5.4 CONVERSION HISTORY
──────────────────────
User Action:  View past conversions
Process:      Query database
Output:       List of all previous inputs/outputs
Use Case:     Reference previous conversions

================================================================================
6. TECHNICAL APPROACHES
================================================================================

6.1 TRANSLITERATION APPROACH
────────────────────────────

Method 1: Phonetic Mapping (Lightweight)
  - Hardcoded English-to-Tamil character mapping
  - Fast, deterministic
  - Limited accuracy for complex words
  - Fallback mechanism when ML models fail

Example Mappings:
  ka → க
  kaa → கா
  ki → கி
  kee → கீ
  ku → கு
  koo → கூ

Method 2: RNN-based Sequence-to-Sequence (Deep Learning)
  - PyTorch implementation
  - Encoder-decoder architecture
  - Learned from training dataset
  - Better accuracy for complex transliteration
  - Model: rnn_transliteration_model.pth

Workflow:
  Input: English text sequence
    ↓
  Encoder: Converts input to fixed-size context vector
    ↓
  Decoder: Generates Tamil character sequence
    ↓
  Output: Tamil script

6.2 SPELL CHECKING APPROACH
────────────────────────────

Method 1: Levenshtein Distance
  - Measures minimum edits (insert/delete/replace)
  - Generates candidates with low distance
  - Fast O(n*m) complexity
  - Good for typo detection

Formula: min(distance(word, candidate)) ≤ threshold

Method 2: Neural Network Corrections
  - BERT model (bert-base-multilingual-cased)
  - Handles context-aware corrections
  - Transformer-based attention mechanism
  - Better understanding of Tamil language semantics

Process:
  Input Text
    ↓
  Tokenization
    ↓
  BERT Embedding
    ↓
  Attention Mechanism
    ↓
  Correction Candidates
    ↓
  Scoring & Ranking
    ↓
  Output: Top corrections

6.3 OCR APPROACH
────────────────

Tool: Tesseract OCR
  - Open-source OCR engine
  - Supports multiple languages
  - Trained on standard fonts
  - Preprocessing (grayscale, thresholding)

Pipeline:
  Image Upload
    ↓
  Preprocessing (PIL)
    ↓
  Tesseract OCR (text extraction)
    ↓
  Transliteration (convert to Tamil)
    ↓
  Correction (spell check)
    ↓
  Output: Corrected Tamil text

Fallback: Mock mode if Tesseract not installed

6.4 AUTHENTICATION APPROACH
────────────────────────────

Technology: JWT (JSON Web Tokens)

Process:
  User Registration
    ↓
  Password Hashing (bcrypt)
    ↓
  User saved to database
    ↓
  User Login
    ↓
  Credentials validated
    ↓
  JWT token generated
    ↓
  Token expires after configured time (default: 30 minutes)
    ↓
  Client stores token
    ↓
  Token sent in Authorization header for API requests
    ↓
  Backend validates token on each request

Security:
  - Passwords hashed with bcrypt
  - Tokens signed with secret key
  - Token expiration enforced
  - OAuth2 scheme for automatic bearer token extraction

================================================================================
7. API ENDPOINTS
================================================================================

7.1 AUTHENTICATION ENDPOINTS
────────────────────────────

POST /auth/register
  Request:  {"username": "user123", "password": "SecurePass123!"}
  Response: {"message": "User registered successfully"}
  Purpose:  Create new user account

POST /auth/login
  Request:  {"username": "user123", "password": "SecurePass123!"}
  Response: {"access_token": "jwt_token", "token_type": "bearer"}
  Purpose:  Authenticate user and get JWT token

7.2 TRANSLITERATION ENDPOINTS
──────────────────────────────

POST /transliterate/text
  Request:  {"text": "vanakkam"}
  Response: {"input": "vanakkam", "output": "வனக்கம்", "confidence": 0.92}
  Purpose:  Transliterate English text to Tamil

POST /transliterate/image
  Request:  Form data with image file
  Response: {"extracted_text": "...", "transliterated": "...", "corrections": [...]}
  Purpose:  OCR on image + transliteration + correction

POST /transliterate/suggest
  Request:  {"partial_text": "வன"}
  Response: {"suggestions": ["வனக்கம்", "வனம்", "வனவாசி"]}
  Purpose:  Get ML-powered suggestions

7.3 MODEL & STATUS ENDPOINTS
─────────────────────────────

GET /model/status
  Response: {"bert_loaded": true, "rnn_loaded": false, "status": "ready"}
  Purpose:  Check which models are loaded

7.4 HISTORY ENDPOINTS
──────────────────────

GET /history (requires authentication)
  Response: [
    {"id": 1, "input": "vanakkam", "output": "வணக்கம்", "timestamp": "2024-06-18T10:30:00"},
    {"id": 2, "input": "hello", "output": "ஹெல்லோ", "timestamp": "2024-06-18T10:35:00"}
  ]
  Purpose:  Get all conversion history for user

DELETE /history/{item_id} (requires authentication)
  Response: {"message": "History item deleted"}
  Purpose:  Delete specific history item

7.5 ROOT ENDPOINT
──────────────────

GET /
  Response: {"message": "MozhiFlow API running", "version": "2.0.0"}
  Purpose:  Health check / API status

================================================================================
8. DATABASE SCHEMA
================================================================================

8.1 USER TABLE
──────────────
Column          Type        Constraints
────────────────────────────────────────
id              Integer     Primary Key, Auto-increment
username        String      Unique, Not Null
password_hash   String      Not Null
created_at      DateTime    Default: current timestamp

8.2 CONVERSION_HISTORY TABLE
─────────────────────────────
Column          Type        Constraints
────────────────────────────────────────
id              Integer     Primary Key, Auto-increment
user_id         Integer     Foreign Key → User.id
input_text      String      The original input
output_text     String      The transliterated output
input_type      String      'text', 'image', 'suggestion'
model_used      String      'phonetic', 'rnn', 'bert'
confidence      Float       Confidence score (0-1)
created_at      DateTime    Default: current timestamp

SQL (SQLite):
  CREATE TABLE user (
    id INTEGER PRIMARY KEY,
    username VARCHAR UNIQUE NOT NULL,
    password_hash VARCHAR NOT NULL
  );

  CREATE TABLE conversion_history (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    input_text VARCHAR,
    output_text VARCHAR,
    input_type VARCHAR,
    model_used VARCHAR,
    confidence FLOAT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES user(id)
  );

================================================================================
9. ML MODELS
================================================================================

9.1 RNN TRANSLITERATION MODEL
──────────────────────────────
File: models/rnn_transliteration_model.pth
Type: PyTorch Sequence-to-Sequence model
Architecture: 
  - Encoder: LSTM (256 hidden units)
  - Decoder: LSTM (256 hidden units)
  - Embedding: 128 dimensions
  - Attention: Additive attention mechanism

Input:  English text sequence
Output: Tamil character sequence
Training Data: ta.translit.sampled.train.tsv

9.2 BERT CORRECTION MODEL
──────────────────────────
Model: bert-base-multilingual-cased
Source: HuggingFace
Purpose: Multilingual text understanding and correction
Approach: 
  - Masked language modeling
  - Context-aware token prediction
  - Transformer architecture
  - 110M parameters

Application:
  - Spelling correction
  - Word suggestions
  - Context understanding

9.3 VOCABULARY FILES
─────────────────────
File: models/src_vocab.json
  - Source (English) vocabulary mapping
  - Maps English characters to indices
  - Size: ~100 characters

File: models/tgt_vocab.json
  - Target (Tamil) vocabulary mapping
  - Maps Tamil characters to indices
  - Size: ~250+ Tamil characters

================================================================================
10. WORKFLOW & PROCESS FLOW
================================================================================

10.1 USER REGISTRATION FLOW
─────────────────────────────
User Opens App
  ↓
Clicks "Register"
  ↓
Enters username and password
  ↓
Frontend validates input (non-empty, password strength)
  ↓
Sends POST /auth/register to backend
  ↓
Backend validates uniqueness of username
  ↓
Password hashed using bcrypt
  ↓
User saved to database
  ↓
Response: Success message
  ↓
User redirected to login screen

10.2 USER LOGIN FLOW
─────────────────────
User Enters Credentials
  ↓
Frontend sends POST /auth/login
  ↓
Backend queries user by username
  ↓
Password verified against hash
  ↓
JWT token generated (valid for 30 minutes)
  ↓
Token returned to frontend
  ↓
Token stored in app memory/local storage
  ↓
User redirected to home screen
  ↓
All subsequent requests include token in Authorization header

10.3 TEXT TRANSLITERATION FLOW
───────────────────────────────
User Enters English Text
  ↓
Clicks "Transliterate"
  ↓
Frontend sends POST /transliterate/text with {"text": "vanakkam"}
  ↓
Backend receives request
  ↓
STEP 1: Apply phonetic mapping (fast)
  vanakkam → வணக்கம் (basic mapping)
  ↓
STEP 2: Apply RNN model (if available)
  Takes phonetic output and refines it
  Returns: வணக்கம்
  Confidence: 0.92
  ↓
STEP 3: Apply BERT corrections (if available)
  Checks spelling and context
  Returns: வணக்கம் (confirmed correct)
  ↓
STEP 4: Save to history
  INSERT INTO conversion_history (user_id, input_text, output_text, ...)
  ↓
STEP 5: Return response
  {"input": "vanakkam", "output": "வணக்கம்", "confidence": 0.92}
  ↓
Frontend displays result to user
  ↓
User can copy, share, or continue transliterating

10.4 IMAGE OCR FLOW
────────────────────
User Selects Image
  ↓
Clicks "Upload Image"
  ↓
Frontend sends POST /transliterate/image with file
  ↓
Backend receives image
  ↓
STEP 1: Image preprocessing
  Load image with PIL
  Convert to grayscale
  Apply filters if needed
  ↓
STEP 2: OCR extraction
  Run Tesseract OCR
  Extract text from image
  Example: "Hello World"
  ↓
STEP 3: Transliteration
  Send extracted text to transliteration pipeline
  Result: "ஹெல்லோ வொர்ல்ட்"
  ↓
STEP 4: Correction
  Apply spell checking
  Suggest alternatives if needed
  ↓
STEP 5: Save to history
  ↓
STEP 6: Return response
  {"extracted_text": "Hello World", "transliterated": "ஹெல்லோ வொர்ல்ட்"}
  ↓
Frontend displays image with overlaid text and translation

10.5 TEXT CORRECTION FLOW
──────────────────────────
User Enters Text for Correction
  ↓
Backend receives POST /transliterate/suggest
  ↓
STEP 1: Levenshtein distance check
  Find similar words in dictionary
  Generate candidates
  ↓
STEP 2: BERT model evaluation
  Score each candidate contextually
  Rank by probability
  ↓
STEP 3: Return suggestions
  Top 5 most likely corrections
  With confidence scores
  ↓
Frontend displays dropdown with suggestions
  ↓
User selects suggestion or types alternative
  ↓
Selection saved to history

10.6 HISTORY VIEW FLOW
───────────────────────
User Clicks "History"
  ↓
Frontend sends GET /history with JWT token
  ↓
Backend authenticates token
  ↓
Backend queries conversion_history table for user_id
  ↓
Results sorted by timestamp (newest first)
  ↓
Response: Array of history items
  ↓
Frontend displays paginated list
  ↓
User can:
  - Click to view details
  - Delete individual items (DELETE /history/{id})
  - Search by input/output
  - Clear all history

10.7 MODEL LOADING FLOW
────────────────────────
Application Startup
  ↓
FastAPI startup event triggered
  ↓
Database initialized
  ↓
STEP 1: Try to load HF BERT model
  Model URL: ai4bharat/IndicBERT
  If fails: Fallback to bert-base-multilingual-cased
  ↓
STEP 2: Load in background thread (non-blocking)
  Allows API to start immediately
  ↓
STEP 3: RNN model available at inference time
  Loaded from: models/rnn_transliteration_model.pth
  ↓
STEP 4: Vocab files loaded
  src_vocab.json and tgt_vocab.json
  ↓
Status: Ready for requests
  ↓
All models loaded → Full feature availability
  Partial models loaded → Fallback modes active

================================================================================
FEATURES SUMMARY
================================================================================

✓ User Authentication (Registration & Login)
✓ Text Transliteration (English to Tamil)
✓ Image OCR with Auto-Transliteration
✓ Smart Text Correction & Suggestions
✓ Conversion History with Search
✓ Multi-model ML Pipeline (Phonetic + RNN + BERT)
✓ REST API with Interactive Documentation
✓ Mobile-friendly Flutter Interface
✓ JWT-based Authorization
✓ Responsive Error Handling

================================================================================
TROUBLESHOOTING
================================================================================

Issue: Tesseract not found (OCR in fallback mode)
Solution: Install Tesseract OCR from: https://github.com/UB-Mannheim/tesseract/wiki

Issue: Models fail to load from HuggingFace
Solution: Ensure internet connection, models auto-fallback to lighter alternatives

Issue: Flutter app won't connect to backend
Solution: Ensure backend is running on localhost:8000, check firewall settings

Issue: JWT token expired
Solution: Token expires after 30 minutes, re-login to get new token

Issue: Database locked (SQLite concurrency)
Solution: Ensure only one instance of app running, restart if needed

================================================================================
PERFORMANCE METRICS
================================================================================

Phonetic Transliteration:     < 10ms
RNN Inference:                100-500ms (GPU: 20-100ms)
BERT Inference:               500ms-2s (GPU: 100-300ms)
OCR Processing:               1-5 seconds per image
Database Query (History):     < 50ms
API Response Time:            10-100ms (excluding model inference)

Recommended Hardware:
- CPU: Dual-core minimum
- RAM: 4GB minimum (8GB recommended)
- GPU: CUDA-enabled for faster ML inference (optional)
- Storage: 500MB minimum

================================================================================
FUTURE ENHANCEMENTS
================================================================================

- Support for other Indian languages (Telugu, Kannada, Malayalam)
- Real-time collaborative translation
- Advanced spell checking with context awareness
- Voice input for transliteration
- Export history to PDF/CSV
- User profile customization
- Dark mode UI theme
- Offline mode with cached models
- API rate limiting and usage analytics
- Multi-user collaboration features

================================================================================
SUPPORT & DOCUMENTATION
================================================================================

API Documentation:     http://localhost:8000/docs (when running)
ReDoc:                 http://localhost:8000/redoc
GitHub Issues:         [Your GitHub repository]
Contributing Guide:    See CONTRIBUTING.md
License:               [Your license]

================================================================================
CONCLUSION
================================================================================

MozhiFlow is a comprehensive solution for Tamil text transliteration and 
correction using modern machine learning techniques. The modular architecture 
allows for easy extensions and improvements. The combination of phonetic mapping, 
RNN models, and BERT transformers provides robust and accurate transliteration 
across various input types and use cases.

For questions or issues, please refer to the API documentation or contact 
the development team.

================================================================================
Last Updated: June 18, 2026
Version: 2.0.0
================================================================================
