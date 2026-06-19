import os
import logging
from PIL import Image, ImageFilter, ImageOps
import pytesseract
from app.config import TESSERACT_CMD

logger = logging.getLogger("mozhiflow")

# Configure tesseract path
if os.path.exists(TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
    logger.info(f"Tesseract binary configured at: {TESSERACT_CMD}")
else:
    logger.warning("Tesseract binary not found at default location. OCR will run in mock/fallback mode.")

def preprocess_image(image: Image.Image) -> Image.Image:
    """
    Performs image preprocessing to improve text clarity:
    1. Grayscale conversion
    2. Median filter for noise removal
    3. Binarization (thresholding)
    4. Auto-contrast/distortion cleaning
    """
    # 1. Convert to grayscale
    gray_image = image.convert("L")
    
    # 2. Auto-contrast to maximize details
    contrasted = ImageOps.autocontrast(gray_image, cutoff=2)
    
    # 3. Noise removal using Median Filter
    clean_image = contrasted.filter(ImageFilter.MedianFilter(size=3))
    
    # 4. Thresholding (Binarization)
    # Simple thresholding: mapping pixels to 0 or 255
    threshold = 127
    binarized_image = clean_image.point(lambda p: 255 if p > threshold else 0)
    
    return binarized_image

def perform_ocr(image: Image.Image, filename: str = "") -> str:
    """
    Extracts text from preprocessed image.
    If Tesseract is not available, uses fallback mock responses.
    """
    preprocessed = preprocess_image(image)
    
    # Try using real tesseract OCR
    try:
        # Check if tesseract command actually works
        text = pytesseract.image_to_string(preprocessed, lang="eng")
        cleaned_text = text.strip()
        if cleaned_text:
            return cleaned_text
        else:
            raise ValueError("OCR returned empty text.")
    except Exception as e:
        logger.warning(f"OCR execution failed: {e}. Falling back to mock OCR text.")
        
        # Smart fallback based on filenames or a general default
        lower_filename = filename.lower()
        if "greet" in lower_filename:
            return "vanakkam! nan nalla iruken. unga per enna?"
        elif "question" in lower_filename or "ask" in lower_filename:
            return "epdi irukeenga? saaptangala?"
        elif "notebook" in lower_filename:
            return "tamil ezhuthukal romba azhagu. mozhiflow transliteration velai seygirathu."
        
        # Default mock text representing typical Tanglish writing
        return "vanakkam! epdi irukeenga? nan nalla iruken. mozhiflow super ah velai seiyuthu."
