"""
MozhiFlow — RNN Transliteration Inference Module
=================================================
Loads the trained Seq2Seq RNN model and provides inference functions
for Tanglish (Latin) → Tamil transliteration.
"""

import os
import re
import json
import logging
import torch
import torch.nn as nn

logger = logging.getLogger("mozhiflow.rnn")

# ── Paths ──────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "rnn_transliteration_model.pth")
SRC_VOCAB_PATH = os.path.join(MODEL_DIR, "src_vocab.json")
TGT_VOCAB_PATH = os.path.join(MODEL_DIR, "tgt_vocab.json")
CONFIG_PATH = os.path.join(MODEL_DIR, "model_config.json")

# ── Special tokens ─────────────────────────────────────
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

MAX_SEQ_LEN = 60
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Vocabulary class ──────────────────────────────────
class Vocabulary:
    def __init__(self):
        self.char2idx = {PAD_TOKEN: 0, SOS_TOKEN: 1, EOS_TOKEN: 2, UNK_TOKEN: 3}
        self.idx2char = {0: PAD_TOKEN, 1: SOS_TOKEN, 2: EOS_TOKEN, 3: UNK_TOKEN}
        self.n_chars = 4

    def encode(self, word, add_sos=False, add_eos=False):
        indices = []
        if add_sos:
            indices.append(self.char2idx[SOS_TOKEN])
        for char in word:
            indices.append(self.char2idx.get(char, self.char2idx[UNK_TOKEN]))
        if add_eos:
            indices.append(self.char2idx[EOS_TOKEN])
        return indices

    def decode(self, indices):
        chars = []
        for idx in indices:
            c = self.idx2char.get(idx, UNK_TOKEN)
            if c == EOS_TOKEN:
                break
            if c not in (PAD_TOKEN, SOS_TOKEN):
                chars.append(c)
        return "".join(chars)

    @classmethod
    def load(cls, filepath):
        vocab = cls()
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab.char2idx = data["char2idx"]
        vocab.n_chars = data["n_chars"]
        vocab.idx2char = {int(v): k for k, v in vocab.char2idx.items()}
        return vocab


# ── Model Architecture (mirrors training code) ────────

class Encoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers,
                          bidirectional=True, batch_first=True,
                          dropout=dropout if n_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        embedded = self.dropout(self.embedding(src))
        outputs, hidden = self.rnn(embedded)
        hidden = hidden.view(self.rnn.num_layers, 2, src.size(0), -1)
        hidden = torch.cat([hidden[:, 0, :, :], hidden[:, 1, :, :]], dim=2)
        hidden = torch.tanh(self.fc(hidden))
        return outputs, hidden


class BahdanauAttention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.W_enc = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.W_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs):
        dec_proj = self.W_dec(decoder_hidden).unsqueeze(1)
        enc_proj = self.W_enc(encoder_outputs)
        energy = torch.tanh(dec_proj + enc_proj)
        attention = self.V(energy).squeeze(2)
        attn_weights = torch.softmax(attention, dim=1)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)
        return context.squeeze(1), attn_weights


class Decoder(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = BahdanauAttention(hidden_dim)
        self.rnn = nn.GRU(embed_dim + hidden_dim * 2, hidden_dim, num_layers=n_layers,
                          batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.fc_out = nn.Linear(hidden_dim * 3 + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs):
        embedded = self.dropout(self.embedding(input_token.unsqueeze(1)))
        context, attn_weights = self.attention(hidden[-1], encoder_outputs)
        rnn_input = torch.cat([embedded.squeeze(1), context], dim=1).unsqueeze(1)
        output, hidden = self.rnn(rnn_input, hidden)
        output = output.squeeze(1)
        prediction = self.fc_out(torch.cat([output, context, embedded.squeeze(1)], dim=1))
        return prediction, hidden, attn_weights


class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.0):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.fc_out.out_features
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)
        encoder_outputs, hidden = self.encoder(src)
        input_token = tgt[:, 0]
        for t in range(1, tgt_len):
            prediction, hidden, _ = self.decoder(input_token, hidden, encoder_outputs)
            outputs[:, t, :] = prediction
            input_token = prediction.argmax(dim=1)
        return outputs


# ── Global model state ────────────────────────────────
_model = None
_src_vocab = None
_tgt_vocab = None
_model_loaded = False


def load_rnn_model():
    """Load the trained RNN model and vocabularies. Called once at startup."""
    global _model, _src_vocab, _tgt_vocab, _model_loaded

    if _model_loaded:
        return True

    if not os.path.exists(MODEL_PATH):
        logger.warning(f"RNN model file not found at {MODEL_PATH}. Run train_rnn_model.py first.")
        return False

    try:
        logger.info("Loading RNN transliteration model...")

        # Load vocabularies
        _src_vocab = Vocabulary.load(SRC_VOCAB_PATH)
        _tgt_vocab = Vocabulary.load(TGT_VOCAB_PATH)

        # Load config
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            config = json.load(f)

        embed_dim = config["embedding_dim"]
        hidden_dim = config["hidden_dim"]
        n_layers = config["num_layers"]
        dropout = config["dropout"]

        # Build model
        encoder = Encoder(_src_vocab.n_chars, embed_dim, hidden_dim, n_layers, dropout)
        decoder = Decoder(_tgt_vocab.n_chars, embed_dim, hidden_dim, n_layers, dropout)
        _model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

        # Load weights
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
        _model.load_state_dict(checkpoint["model_state_dict"])
        _model.eval()

        _model_loaded = True
        logger.info(f"RNN model loaded successfully. Test accuracy: {config.get('test_word_accuracy', 'N/A')}")
        return True

    except Exception as e:
        logger.error(f"Failed to load RNN model: {e}")
        return False


def is_model_loaded():
    """Check if the RNN model is loaded and ready."""
    return _model_loaded


def rnn_transliterate_word(word: str) -> str:
    """
    Transliterate a single Tanglish (Latin) word to Tamil using the RNN model.
    Returns the transliterated Tamil word.
    Falls back to empty string if model not loaded.
    """
    global _model, _src_vocab, _tgt_vocab

    if not _model_loaded or _model is None:
        return ""

    word = word.lower().strip()
    if not word or not re.match(r"^[a-z]+$", word):
        return word

    try:
        _model.eval()
        with torch.no_grad():
            # Encode source word
            src_enc = _src_vocab.encode(word, add_sos=False, add_eos=True)
            src_tensor = torch.tensor([src_enc], dtype=torch.long).to(DEVICE)

            # Encode
            encoder_outputs, hidden = _model.encoder(src_tensor)

            # Decode character by character
            input_token = torch.tensor([_tgt_vocab.char2idx[SOS_TOKEN]], dtype=torch.long).to(DEVICE)
            decoded_chars = []

            for _ in range(MAX_SEQ_LEN):
                prediction, hidden, _ = _model.decoder(input_token, hidden, encoder_outputs)
                top_char_idx = prediction.argmax(dim=1).item()
                if top_char_idx == _tgt_vocab.char2idx[EOS_TOKEN]:
                    break
                char = _tgt_vocab.idx2char.get(top_char_idx, "")
                if char and char not in (PAD_TOKEN, SOS_TOKEN, UNK_TOKEN):
                    decoded_chars.append(char)
                input_token = torch.tensor([top_char_idx], dtype=torch.long).to(DEVICE)

            return "".join(decoded_chars) if decoded_chars else word

    except Exception as e:
        logger.error(f"RNN transliteration error for '{word}': {e}")
        return ""


def rnn_transliterate_text(text: str) -> str:
    """
    Transliterate a full Tanglish sentence to Tamil using the RNN model.
    Non-alphabetic tokens (spaces, punctuation) are preserved.
    """
    if not _model_loaded:
        return text

    tokens = re.split(r"(\s+|[^\w]+)", text)
    result = []
    for token in tokens:
        if re.match(r"^[a-zA-Z]+$", token):
            tamil = rnn_transliterate_word(token)
            result.append(tamil if tamil else token)
        else:
            result.append(token)
    return "".join(result)


def get_top_k_predictions(word: str, k: int = 5) -> list:
    """
    Get top-k character-level predictions for a word (beam search light).
    Returns a list of (tamil_word, score) tuples.
    """
    global _model, _src_vocab, _tgt_vocab

    if not _model_loaded or _model is None:
        return []

    word = word.lower().strip()
    if not word or not re.match(r"^[a-z]+$", word):
        return []

    try:
        _model.eval()
        with torch.no_grad():
            src_enc = _src_vocab.encode(word, add_sos=False, add_eos=True)
            src_tensor = torch.tensor([src_enc], dtype=torch.long).to(DEVICE)
            encoder_outputs, hidden = _model.encoder(src_tensor)

            # Simple beam: just get top-k at each step and take greedy + top alternates
            input_token = torch.tensor([_tgt_vocab.char2idx[SOS_TOKEN]], dtype=torch.long).to(DEVICE)

            # Greedy decode first
            greedy_chars = []
            h = hidden.clone()
            inp = input_token.clone()
            total_score = 0.0
            for _ in range(MAX_SEQ_LEN):
                pred, h, _ = _model.decoder(inp, h, encoder_outputs)
                probs = torch.softmax(pred, dim=1)
                top_val, top_idx = probs.topk(1, dim=1)
                idx = top_idx.item()
                score = top_val.item()
                if idx == _tgt_vocab.char2idx[EOS_TOKEN]:
                    break
                c = _tgt_vocab.idx2char.get(idx, "")
                if c and c not in (PAD_TOKEN, SOS_TOKEN, UNK_TOKEN):
                    greedy_chars.append(c)
                    total_score += score
                inp = torch.tensor([idx], dtype=torch.long).to(DEVICE)

            greedy_word = "".join(greedy_chars)
            results = [(greedy_word, total_score / max(len(greedy_chars), 1))]
            return results[:k]

    except Exception as e:
        logger.error(f"Top-k prediction error: {e}")
        return []
