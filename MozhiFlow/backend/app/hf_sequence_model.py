"""
MozhiFlow — Hugging Face Sequence Model for Tamil Text Refinement
=================================================================
Uses a pre-trained transformer model from Hugging Face to:
1. Refine/correct raw Tamil transliteration output
2. Provide next-word predictions for meaningful Tamil text
"""

import os
import re
import logging
from typing import List, Tuple, Optional

logger = logging.getLogger("mozhiflow.hf")

# ── Global state ──────────────────────────────────────
_fill_mask_pipeline = None
_text_gen_pipeline = None
_hf_loaded = False
_hf_load_error = None


def load_hf_models():
    """
    Load Hugging Face models for Tamil text refinement.
    Uses ai4bharat/IndicBERT for masked language modeling (text refinement)
    and a lightweight Tamil text generation model for next-word prediction.
    """
    global _fill_mask_pipeline, _text_gen_pipeline, _hf_loaded, _hf_load_error

    if _hf_loaded:
        return True

    try:
        from transformers import pipeline, AutoTokenizer, AutoModelForMaskedLM
        import torch

        logger.info("Loading Hugging Face models for Tamil refinement...")

        # ── Model 1: Fill-Mask for text refinement ──
        # ai4bharat/IndicBERT is a multilingual BERT trained on Indian languages
        # It supports Tamil and is good for masked word prediction / correction
        try:
            _fill_mask_pipeline = pipeline(
                "fill-mask",
                model="ai4bharat/IndicBERT",
                tokenizer="ai4bharat/IndicBERT",
                device=-1,  # CPU
                top_k=5
            )
            logger.info("IndicBERT fill-mask model loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load IndicBERT: {e}. Trying fallback model...")
            try:
                _fill_mask_pipeline = pipeline(
                    "fill-mask",
                    model="bert-base-multilingual-cased",
                    device=-1,
                    top_k=5
                )
                logger.info("Fallback: bert-base-multilingual-cased loaded for fill-mask.")
            except Exception as e2:
                logger.warning(f"Could not load fallback fill-mask model: {e2}")
                _fill_mask_pipeline = None

        # ── Model 2: Text generation for next-word prediction ──
        try:
            _text_gen_pipeline = pipeline(
                "text-generation",
                model="ai4bharat/IndicBART",
                tokenizer="ai4bharat/IndicBART",
                device=-1,
                max_new_tokens=20
            )
            logger.info("IndicBART text generation model loaded successfully.")
        except Exception as e:
            logger.warning(f"Could not load IndicBART for text generation: {e}")
            _text_gen_pipeline = None

        _hf_loaded = True
        return True

    except ImportError:
        _hf_load_error = "transformers library not installed"
        logger.error("transformers library not installed. HF models unavailable.")
        return False
    except Exception as e:
        _hf_load_error = str(e)
        logger.error(f"Failed to load HF models: {e}")
        return False


def is_hf_loaded() -> bool:
    """Check if Hugging Face models are loaded."""
    return _hf_loaded


def get_hf_status() -> dict:
    """Get detailed status of HF model loading."""
    return {
        "loaded": _hf_loaded,
        "fill_mask_available": _fill_mask_pipeline is not None,
        "text_gen_available": _text_gen_pipeline is not None,
        "error": _hf_load_error,
    }


def refine_tamil_text(raw_tamil: str) -> str:
    """
    Refine Tamil text using the HF fill-mask model.
    
    Strategy:
    - For each word in the Tamil text, mask it and check if the model
      suggests a higher-confidence alternative.
    - Only replace if the suggestion is significantly more confident 
      than keeping the original word.
    
    This acts as a contextual spell-checker for Tamil.
    """
    if not _fill_mask_pipeline or not raw_tamil.strip():
        return raw_tamil

    try:
        words = raw_tamil.split()
        if len(words) < 2:
            # Need at least 2 words for context-based refinement
            return raw_tamil

        refined_words = list(words)
        mask_token = _fill_mask_pipeline.tokenizer.mask_token

        if not mask_token:
            return raw_tamil

        for i, word in enumerate(words):
            # Skip short words (particles, etc.) - they're usually correct
            if len(word) <= 2:
                continue

            # Create masked sentence
            masked_words = list(words)
            masked_words[i] = mask_token
            masked_sentence = " ".join(masked_words)

            try:
                predictions = _fill_mask_pipeline(masked_sentence)
                if predictions and len(predictions) > 0:
                    top_pred = predictions[0]
                    predicted_token = top_pred.get("token_str", "").strip()
                    score = top_pred.get("score", 0.0)

                    # Only replace if:
                    # 1. The prediction is different from original
                    # 2. The confidence is high (> 0.3)
                    # 3. The prediction is a Tamil script word
                    if (predicted_token and
                            predicted_token != word and
                            score > 0.3 and
                            _is_tamil_text(predicted_token)):
                        refined_words[i] = predicted_token
            except Exception:
                # If masking fails for this word, keep original
                continue

        return " ".join(refined_words)

    except Exception as e:
        logger.warning(f"Tamil text refinement failed: {e}")
        return raw_tamil


def predict_next_words(partial_tamil: str, num_suggestions: int = 5) -> List[str]:
    """
    Predict the next word(s) given partial Tamil text.
    Returns a list of suggested next words.
    """
    if not partial_tamil.strip():
        return []

    suggestions = []

    # Try text generation pipeline
    if _text_gen_pipeline:
        try:
            outputs = _text_gen_pipeline(
                partial_tamil,
                max_new_tokens=10,
                num_return_sequences=min(num_suggestions, 3),
                do_sample=True,
                temperature=0.7,
                top_k=50,
            )
            for output in outputs:
                generated = output.get("generated_text", "")
                # Extract the new portion after the input
                if generated.startswith(partial_tamil):
                    new_text = generated[len(partial_tamil):].strip()
                    new_words = new_text.split()
                    if new_words:
                        first_word = new_words[0].strip()
                        if first_word and _is_tamil_text(first_word) and first_word not in suggestions:
                            suggestions.append(first_word)
        except Exception as e:
            logger.warning(f"Text generation prediction failed: {e}")

    # Try fill-mask pipeline as fallback for next-word prediction
    if _fill_mask_pipeline and len(suggestions) < num_suggestions:
        try:
            mask_token = _fill_mask_pipeline.tokenizer.mask_token
            if mask_token:
                masked_input = f"{partial_tamil} {mask_token}"
                predictions = _fill_mask_pipeline(masked_input)
                for pred in predictions:
                    token = pred.get("token_str", "").strip()
                    score = pred.get("score", 0.0)
                    if (token and
                            _is_tamil_text(token) and
                            token not in suggestions and
                            score > 0.05):
                        suggestions.append(token)
                        if len(suggestions) >= num_suggestions:
                            break
        except Exception as e:
            logger.warning(f"Fill-mask next-word prediction failed: {e}")

    return suggestions[:num_suggestions]


def _is_tamil_text(text: str) -> bool:
    """Check if text contains Tamil Unicode characters (U+0B80 - U+0BFF)."""
    tamil_pattern = re.compile(r'[\u0B80-\u0BFF]')
    return bool(tamil_pattern.search(text))


def get_word_suggestions(tanglish_word: str, tamil_candidates: List[str]) -> List[Tuple[str, float]]:
    """
    Given a Tanglish word and its possible Tamil transliterations,
    use the HF model to score which candidate fits best in context.
    Returns sorted list of (candidate, score) tuples.
    """
    if not _fill_mask_pipeline or not tamil_candidates:
        return [(c, 1.0) for c in tamil_candidates]

    # For now, return candidates as-is with equal scores
    # Context-aware scoring would need surrounding sentence context
    return [(c, 1.0 / (i + 1)) for i, c in enumerate(tamil_candidates)]
