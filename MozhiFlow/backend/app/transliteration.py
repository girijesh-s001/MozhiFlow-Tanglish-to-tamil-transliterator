import re

# Independent Vowels (used at the beginning of a word)
IND_VOWELS = {
    "aa": "ஆ",
    "ee": "ஈ",
    "oo": "ஊ",
    "ae": "ஏ",
    "ai": "ஐ",
    "oa": "ஓ",
    "au": "ஔ",
    "a": "அ",
    "i": "இ",
    "u": "உ",
    "e": "எ",
    "o": "ஒ",
}

# Vowel Signs (applied to consonants)
VOWEL_SIGNS = {
    "aa": "ா",
    "ee": "ீ",
    "oo": "ூ",
    "ae": "ே",
    "ai": "ை",
    "oa": "ோ",
    "au": "ௌ",
    "a": "",
    "i": "ி",
    "u": "ு",
    "e": "ெ",
    "o": "ொ",
}

# Consonants mapping to base letters (without pulli)
CONSONANTS = {
    "zh": "ழ",
    "ng": "ங",
    "ch": "ச",
    "nj": "ஞ",
    "th": "த",
    "dh": "த",
    "sh": "ஷ",
    "kh": "க",
    "gh": "க",
    "ph": "ப",
    "bh": "ப",
    "ng": "ங",  # ng sound
    "nh": "ண",   # retroflex n
    "rh": "ற",   # hard r
    "k": "க",
    "g": "க",
    "c": "ச",   # c as ch sound
    "s": "ச",
    "t": "ட",
    "d": "ட",
    "n": "ன",   # default alveolar n
    "p": "ப",
    "b": "ப",
    "m": "ம",
    "y": "ய",
    "r": "ர",
    "l": "ல",
    "v": "வ",
    "w": "வ",
    "z": "ஸ",
    "j": "ஜ",
    "h": "ஹ",
    "q": "கு",  # q as ku
    "x": "க்ஸ", # x as ksha
}

# Pulli / Virama (dot over consonant to make it pure)
PULLI = "்"

def transliterate_word(word: str) -> str:
    """
    Transliterates a single Tanglish word into phonetic Tamil.
    """
    word = word.lower().strip()
    if not word:
        return ""
    
    # If the word is entirely non-alphabetic, return it as-is
    if not re.match(r"^[a-z]+$", word):
        return word

    result = []
    i = 0
    n = len(word)
    
    while i < n:
        # 1. Look for consonant prefix at current index
        consonant_match = None
        consonant_len = 0
        
        # Check 2-char consonants then 1-char consonants
        for length in [2, 1]:
            if i + length <= n:
                candidate = word[i : i + length]
                if candidate in CONSONANTS:
                    consonant_match = CONSONANTS[candidate]
                    consonant_len = length
                    
                    # Rule: Start of word 'n' is usually dental 'ந' (e.g. nalla -> நல்ல)
                    if candidate == "n" and i == 0:
                        consonant_match = "ந"
                    break
        
        if consonant_match:
            # Consonant found. Now check for a subsequent vowel
            i += consonant_len
            vowel_match = None
            vowel_len = 0
            
            # Check 2-char vowels then 1-char vowels
            for length in [2, 1]:
                if i + length <= n:
                    candidate = word[i : i + length]
                    if candidate in VOWEL_SIGNS:
                        vowel_match = VOWEL_SIGNS[candidate]
                        vowel_len = length
                        break
            
            if vowel_match is not None:
                # Syllable = Consonant + Vowel Sign
                result.append(consonant_match + vowel_match)
                i += vowel_len
            else:
                # Consonant alone = Consonant + Pulli
                result.append(consonant_match + PULLI)
        else:
            # 2. No consonant matches. Look for independent vowel prefix
            vowel_match = None
            vowel_len = 0
            
            for length in [2, 1]:
                if i + length <= n:
                    candidate = word[i : i + length]
                    if candidate in IND_VOWELS:
                        vowel_match = IND_VOWELS[candidate]
                        vowel_len = length
                        break
            
            if vowel_match:
                result.append(vowel_match)
                i += vowel_len
            else:
                # If neither matches, keep the character as is (fallback)
                result.append(word[i])
                i += 1
                
    return "".join(result)

def transliterate_text(text: str) -> str:
    """
    Splits input text by words and transliterates each word, keeping spaces and symbols.
    """
    # Pattern splits on words vs non-word character sequences
    tokens = re.split(r"(\s+|[^\w]+)", text)
    result = []
    
    for token in tokens:
        if re.match(r"^[a-zA-Z]+$", token):
            result.append(transliterate_word(token))
        else:
            result.append(token)
            
    return "".join(result)
