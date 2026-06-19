import re
import logging
import urllib.request
import urllib.parse
import json
from app.transliteration import transliterate_word

logger = logging.getLogger("mozhiflow.correction")

# ── No longer using RNN in this module ──

try:
    from app.hf_sequence_model import refine_tamil_text, is_hf_loaded
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    def refine_tamil_text(t): return t
    def is_hf_loaded(): return False


# ── Direct Tanglish-to-Tamil mapping for high-frequency spoken/informal words ──
TANGLISH_TO_TAMIL_DICT = {
    "epdi": "எப்படி",
    "eppadi": "எப்படி",
    "epadi": "எப்படி",
    "epadii": "எப்படி",
    "eppadii": "எப்படி",
    "eppaddy": "எப்படி",
    "nalla": "நல்ல",
    "nallaa": "நல்லா",
    "iruken": "இருக்கிறேன்",
    "irukkeen": "இருக்கிறேன்",
    "irukenga": "இருக்கிறீர்கள்",
    "irukeenga": "இருக்கிறீர்கள்",
    "irukinga": "இருக்கிறீர்கள்",
    "irukingala": "இருக்கிறீர்களா",
    "vanakkam": "வணக்கம்",
    "wanakkam": "வணக்கம்",
    "vanakka": "வணக்கம்",
    "vanaka": "வணக்கம்",
    "adakka": "அடக்க",
    "aavadey": "ஆவடை",
    "enna": "என்ன",
    "per": "பெயர்",
    "peyar": "பெயர்",
    "unga": "உங்களுடைய",
    "ungada": "உங்களுடைய",
    "sapta": "சாப்பிட்டேன்",
    "sapteen": "சாப்பிட்டேன்",
    "sapten": "சாப்பிட்டேன்",
    "sapteengala": "சாப்பிட்டீர்களா",
    "poda": "போடா",
    "varalaaru": "வரலாறு",
    "veetla": "வீட்டில்",
    "veedu": "வீடு",
    "nan": "நான்",
    "naan": "நான்",
    "sugama": "சுகமா",
    "sugam": "சுகம்",
    "anal": "ஆனால்",
    "aana": "ஆனால்",
    "romba": "ரொம்ப",
    "azhagu": "அழகு",
    "tamil": "தமிழ்",
    "thamizh": "தமிழ்",
    "ezhuthu": "எழுத்து",
    "ezhuthukal": "எழுத்துக்கள்",
    "velai": "வேலை",
    "seiyuthu": "செய்கிறது",
    "seiyuthuu": "செய்கிறது",
    "seigirathu": "செய்கிறது",
    "super": "சூப்பர்",
    "flow": "ஓட்டம்",
    "amma": "அம்மா",
    "appa": "அப்பா",
    "anna": "அண்ணன்",
    "akka": "அக்கா",
    "thambi": "தம்பி",
    "thangachi": "தங்கச்சி",
    "pathivugal": "பதிவுகள்",
    "amal": "அமல்",
    "po": "போ",
    "va": "வா",
    "yaen": "ஏன்",
    "yen": "ஏன்",
    "vanga": "வாருங்கள்",
    "vaanga": "வாருங்கள்",
    "ponga": "போங்கள்",
    "poanga": "போங்கள்",
    "thozha": "தோழா",
    "nanba": "நண்பா",
    "padam": "படம்",
    "padikkuthu": "படிக்கிறது",
    "padikkireen": "படிக்கிறேன்",
    "ponnu": "பொண்ணு",
    "pasanga": "பசங்க",
    "ooru": "ஊரு",
    "kadai": "கடை",
    "saapadu": "சாப்பாடு",
    "koil": "கோயில்",
    "mazhai": "மழை",
    "veyyil": "வெயில்",
    "kaalaila": "காலையில்",
    "maalai": "மாலை",
    "iravu": "இரவு",
    "pagal": "பகல்",
    "thanni": "தண்ணீர்",
    "soru": "சோறு",
    "paalu": "பால்",
    "kaapi": "காப்பி",
    "tea": "டீ",
    "bus": "பஸ்",
    "school": "பள்ளிக்கூடம்",
    "college": "கல்லூரி",
    "mapla": "மாப்ல",
    "mapillai": "மாப்பிள்ளை",
    "theni": "தேனி",
    "irunthu": "இருந்து",
    "vada": "வாடா",
    "vela": "வேலை",
    "panam": "பணம்",
    "friend": "நண்பன்",
    "love": "காதல்",
    "kadhal": "காதல்",
    "kalyanam": "கல்யாணம்",
    "paiyan": "பையன்",
    "irundhu": "இருந்து",
    "adhey": "அதே",
    "aghey": "அதே",
    "idhu": "இது",
    "adhum": "அதும்",
    "ivvalavu": "இவ்வளவு",
    "avvalavu": "அவ்வளவு",
    "yellai": "எல்லை",
    "ella": "எல்லா",
    "sari": "சரி",
    "thaane": "தானே",
    "dhan": "தான்",
    "mattum": "மட்டும்",
    "mathrum": "மட்டும்",
    "aanal": "ஆனால்",
    "aval": "அவள்",
    "avan": "அவன்",
    "avanga": "அவங்க",
    "ivanga": "இவங்க",
    "yaavai": "யாவை",
    "yaar": "யார்",
    "yenga": "யெங்க",
    "engga": "எங்க",
    "enga": "எங்க",
}

# ── Tamil vocabulary for Levenshtein correction ──
TAMIL_VOCABULARY = list(set(TANGLISH_TO_TAMIL_DICT.values())) + [
    "தமிழ்", "தமிழ்நாடு", "மொழி", "செய்கிறது", "இருக்கிறேன்",
    "எழுத்துக்கள்", "வேலை", "பதிவுகள்", "வரலாறு", "அழகு",
    "அமல்", "வணக்கம்", "எப்படி", "நண்பா", "சாப்பிட்டேன்",
    "சாப்பிட்டீர்களா", "இருக்கிறீர்கள்", "இருக்கிறீர்களா",
    "உங்களுடைய", "நான்", "சூப்பர்", "பெயர்", "அம்மா", "அப்பா"
]


def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Computes the Levenshtein distance between two strings.
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)
    
    previous_row = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row
        
    return previous_row[-1]


def google_transliterate_word(word: str) -> str:
    """Uses Google Input Tools API for highly accurate Tanglish to Tamil transliteration."""
    try:
        url = f"https://inputtools.google.com/request?text={urllib.parse.quote(word)}&itc=ta-t-i0-und&num=1&cp=0&cs=1&ie=utf-8&oe=utf-8&app=demopage"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=3) as response:
            res = json.loads(response.read().decode('utf-8'))
            if res[0] == "SUCCESS" and len(res[1]) > 0:
                candidates = res[1][0][1]
                if candidates:
                    return candidates[0]
    except Exception as e:
        logger.warning(f"Google API transliteration failed for '{word}': {e}")
    return ""

def correct_word(word: str) -> str:
    """
    Enhanced correction pipeline:
    1. Direct dictionary match of Tanglish → Tamil
    2. Google Input Tools API (highly accurate transliteration)
    3. Rule-based phonetic transliteration (fallback)
    4. Levenshtein distance correction against vocabulary
    5. HF model refinement (applied at sentence level in correct_text)
    """
    cleaned_word = word.lower().strip()
    if not cleaned_word:
        return ""
    
    # Only process alphabetic tokens (Tanglish words)
    if not re.match(r"^[a-z]+$", cleaned_word):
        return word

    # ── Phase 1: Direct dictionary lookup ──
    if cleaned_word in TANGLISH_TO_TAMIL_DICT:
        return TANGLISH_TO_TAMIL_DICT[cleaned_word]

    # ── Phase 2: Google Input Tools API ──
    google_result = google_transliterate_word(cleaned_word)
    if google_result:
        transliterated = google_result
    else:
        # ── Phase 3: Rule-based phonetic transliteration (fallback) ──
        transliterated = transliterate_word(cleaned_word)

    # ── Phase 3: Levenshtein distance correction against vocabulary ──
    if transliterated in TAMIL_VOCABULARY:
        return transliterated

    best_match = transliterated
    min_dist = 999
    
    for vocab_word in TAMIL_VOCABULARY:
        dist = levenshtein_distance(transliterated, vocab_word)
        if dist < min_dist:
            min_dist = dist
            best_match = vocab_word

    threshold = 1 if len(transliterated) <= 3 else 2
    
    if min_dist <= threshold:
        return best_match

    return transliterated


def correct_text(text: str) -> str:
    """
    Corrects a sentence of Tanglish words into Tamil Unicode.
    Pipeline: Word-level correction → HF sentence refinement
    """
    tokens = re.split(r"(\s+|[^\w]+)", text)
    result = []
    
    for token in tokens:
        if re.match(r"^[a-zA-Z]+$", token):
            result.append(correct_word(token))
        else:
            result.append(token)
    
    word_level_output = "".join(result)
    
    # ── Phase 5: HF sentence-level refinement ──
    if HF_AVAILABLE and is_hf_loaded():
        try:
            refined = refine_tamil_text(word_level_output)
            if refined and refined.strip():
                return refined
        except Exception as e:
            logger.warning(f"HF refinement failed, using word-level output: {e}")
    
    return word_level_output


def get_pipeline_status() -> dict:
    """Get the status of all correction pipeline components."""
    return {
        "dictionary_words": len(TANGLISH_TO_TAMIL_DICT),
        "vocabulary_size": len(TAMIL_VOCABULARY),
        "hf_available": HF_AVAILABLE and is_hf_loaded(),
    }
