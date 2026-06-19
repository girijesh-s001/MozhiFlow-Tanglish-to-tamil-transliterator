"""
MozhiFlow - RNN Seq2Seq Transliteration Model Training
=======================================================
Trains a character-level Encoder-Decoder model with Bahdanau Attention
on the Tanglish (Latin) → Tamil transliteration dataset.

Usage:
    python train_rnn_model.py
"""

import os
import json
import math
import random
import time
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# ============================================================
# CONFIGURATION
# ============================================================

DATASET_DIR = os.path.join(os.path.dirname(__file__), "dataset")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
TRAIN_FILE = os.path.join(DATASET_DIR, "ta.translit.sampled.train.tsv")
DEV_FILE = os.path.join(DATASET_DIR, "ta.translit.sampled.dev.tsv")
TEST_FILE = os.path.join(DATASET_DIR, "ta.translit.sampled.test.tsv")

# Hyperparameters
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 128
LEARNING_RATE = 0.001
NUM_EPOCHS = 5
TEACHER_FORCING_RATIO = 0.5
MAX_SEQ_LEN = 60
GRAD_CLIP = 1.0

# Special tokens
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"
UNK_TOKEN = "<UNK>"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# DATA LOADING & VOCABULARY
# ============================================================

class Vocabulary:
    """Character-level vocabulary for source (Latin) and target (Tamil)."""

    def __init__(self):
        self.char2idx = {PAD_TOKEN: 0, SOS_TOKEN: 1, EOS_TOKEN: 2, UNK_TOKEN: 3}
        self.idx2char = {0: PAD_TOKEN, 1: SOS_TOKEN, 2: EOS_TOKEN, 3: UNK_TOKEN}
        self.n_chars = 4

    def add_word(self, word):
        for char in word:
            if char not in self.char2idx:
                self.char2idx[char] = self.n_chars
                self.idx2char[self.n_chars] = char
                self.n_chars += 1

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

    def save(self, filepath):
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"char2idx": self.char2idx, "n_chars": self.n_chars}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath):
        vocab = cls()
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab.char2idx = data["char2idx"]
        vocab.n_chars = data["n_chars"]
        vocab.idx2char = {int(v): k for k, v in vocab.char2idx.items()}
        return vocab


def load_tsv_data(filepath, max_items=2000):
    """Load TSV transliteration data. Format: Tamil\tLatin\tFrequency
    Returns list of (latin_word, tamil_word) pairs, weighted by frequency.
    """
    pairs = []
    count = 0
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            if count >= max_items:
                break
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) >= 3:
                tamil_word = parts[0].strip()
                latin_word = parts[1].strip()
                pairs.append((latin_word, tamil_word))
                count += 1
            elif len(parts) == 2:
                tamil_word = parts[0].strip()
                latin_word = parts[1].strip()
                pairs.append((latin_word, tamil_word))
                count += 1
    return pairs


def build_vocabularies(pairs):
    """Build source and target character vocabularies from data pairs."""
    src_vocab = Vocabulary()
    tgt_vocab = Vocabulary()
    for src, tgt in pairs:
        src_vocab.add_word(src)
        tgt_vocab.add_word(tgt)
    return src_vocab, tgt_vocab


# ============================================================
# DATASET & DATALOADER
# ============================================================

class TransliterationDataset(Dataset):
    """PyTorch dataset for transliteration pairs."""

    def __init__(self, pairs, src_vocab, tgt_vocab, max_len=MAX_SEQ_LEN):
        self.pairs = pairs
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        src_enc = self.src_vocab.encode(src, add_sos=False, add_eos=True)
        tgt_enc = self.tgt_vocab.encode(tgt, add_sos=True, add_eos=True)
        return torch.tensor(src_enc, dtype=torch.long), torch.tensor(tgt_enc, dtype=torch.long)


def collate_fn(batch):
    """Pad sequences to the same length within a batch."""
    src_seqs, tgt_seqs = zip(*batch)
    src_lens = [len(s) for s in src_seqs]
    tgt_lens = [len(t) for t in tgt_seqs]
    max_src = min(max(src_lens), MAX_SEQ_LEN)
    max_tgt = min(max(tgt_lens), MAX_SEQ_LEN)

    src_padded = torch.zeros(len(batch), max_src, dtype=torch.long)
    tgt_padded = torch.zeros(len(batch), max_tgt, dtype=torch.long)

    for i, (src, tgt) in enumerate(zip(src_seqs, tgt_seqs)):
        s_len = min(len(src), max_src)
        t_len = min(len(tgt), max_tgt)
        src_padded[i, :s_len] = src[:s_len]
        tgt_padded[i, :t_len] = tgt[:t_len]

    return src_padded, tgt_padded


# ============================================================
# MODEL ARCHITECTURE
# ============================================================

class Encoder(nn.Module):
    """Bidirectional GRU encoder for character sequences."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.GRU(embed_dim, hidden_dim, num_layers=n_layers,
                          bidirectional=True, batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.fc = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src):
        # src: [batch, src_len]
        embedded = self.dropout(self.embedding(src))  # [batch, src_len, embed_dim]
        outputs, hidden = self.rnn(embedded)  # outputs: [batch, src_len, hidden*2]
        # hidden: [n_layers*2, batch, hidden]
        # Concatenate forward and backward final hidden states
        hidden = hidden.view(self.rnn.num_layers, 2, src.size(0), -1)
        hidden = torch.cat([hidden[:, 0, :, :], hidden[:, 1, :, :]], dim=2)  # [n_layers, batch, hidden*2]
        hidden = torch.tanh(self.fc(hidden))  # [n_layers, batch, hidden]
        return outputs, hidden


class BahdanauAttention(nn.Module):
    """Bahdanau (additive) attention mechanism."""

    def __init__(self, hidden_dim):
        super().__init__()
        self.W_enc = nn.Linear(hidden_dim * 2, hidden_dim, bias=False)
        self.W_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.V = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, decoder_hidden, encoder_outputs):
        # decoder_hidden: [batch, hidden]
        # encoder_outputs: [batch, src_len, hidden*2]
        dec_proj = self.W_dec(decoder_hidden).unsqueeze(1)  # [batch, 1, hidden]
        enc_proj = self.W_enc(encoder_outputs)  # [batch, src_len, hidden]
        energy = torch.tanh(dec_proj + enc_proj)  # [batch, src_len, hidden]
        attention = self.V(energy).squeeze(2)  # [batch, src_len]

        # Mask padding (zeros in encoder_outputs)
        attn_weights = torch.softmax(attention, dim=1)  # [batch, src_len]
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)  # [batch, 1, hidden*2]
        return context.squeeze(1), attn_weights


class Decoder(nn.Module):
    """GRU decoder with Bahdanau attention."""

    def __init__(self, vocab_size, embed_dim, hidden_dim, n_layers, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.attention = BahdanauAttention(hidden_dim)
        self.rnn = nn.GRU(embed_dim + hidden_dim * 2, hidden_dim, num_layers=n_layers,
                          batch_first=True, dropout=dropout if n_layers > 1 else 0)
        self.fc_out = nn.Linear(hidden_dim * 3 + embed_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_token, hidden, encoder_outputs):
        # input_token: [batch]
        embedded = self.dropout(self.embedding(input_token.unsqueeze(1)))  # [batch, 1, embed_dim]
        context, attn_weights = self.attention(hidden[-1], encoder_outputs)  # context: [batch, hidden*2]
        rnn_input = torch.cat([embedded.squeeze(1), context], dim=1).unsqueeze(1)  # [batch, 1, embed+hidden*2]
        output, hidden = self.rnn(rnn_input, hidden)  # output: [batch, 1, hidden]
        output = output.squeeze(1)  # [batch, hidden]
        prediction = self.fc_out(torch.cat([output, context, embedded.squeeze(1)], dim=1))  # [batch, vocab_size]
        return prediction, hidden, attn_weights


class Seq2Seq(nn.Module):
    """Complete Seq2Seq model combining Encoder and Decoder."""

    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size).to(self.device)
        encoder_outputs, hidden = self.encoder(src)

        # First input is SOS token
        input_token = tgt[:, 0]

        for t in range(1, tgt_len):
            prediction, hidden, _ = self.decoder(input_token, hidden, encoder_outputs)
            outputs[:, t, :] = prediction

            # Teacher forcing
            if random.random() < teacher_forcing_ratio:
                input_token = tgt[:, t]
            else:
                input_token = prediction.argmax(dim=1)

        return outputs


# ============================================================
# TRAINING
# ============================================================

def train_epoch(model, dataloader, optimizer, criterion, clip, tf_ratio):
    model.train()
    total_loss = 0
    for src, tgt in dataloader:
        src, tgt = src.to(DEVICE), tgt.to(DEVICE)
        optimizer.zero_grad()
        output = model(src, tgt, tf_ratio)
        # Reshape for loss calculation (skip first token which is SOS)
        output = output[:, 1:, :].contiguous().view(-1, output.size(2))
        tgt = tgt[:, 1:].contiguous().view(-1)
        loss = criterion(output, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for src, tgt in dataloader:
            src, tgt = src.to(DEVICE), tgt.to(DEVICE)
            output = model(src, tgt, 0)  # No teacher forcing
            output = output[:, 1:, :].contiguous().view(-1, output.size(2))
            tgt = tgt[:, 1:].contiguous().view(-1)
            loss = criterion(output, tgt)
            total_loss += loss.item()
    return total_loss / len(dataloader)


def compute_word_accuracy(model, pairs, src_vocab, tgt_vocab, max_samples=2000):
    """Compute exact word-match accuracy on a set of pairs."""
    model.eval()
    correct = 0
    total = 0
    sampled = random.sample(pairs, min(max_samples, len(pairs)))

    with torch.no_grad():
        for src_word, tgt_word in sampled:
            src_enc = src_vocab.encode(src_word, add_sos=False, add_eos=True)
            src_tensor = torch.tensor([src_enc], dtype=torch.long).to(DEVICE)

            encoder_outputs, hidden = model.encoder(src_tensor)

            input_token = torch.tensor([tgt_vocab.char2idx[SOS_TOKEN]], dtype=torch.long).to(DEVICE)
            decoded_chars = []

            for _ in range(MAX_SEQ_LEN):
                prediction, hidden, _ = model.decoder(input_token, hidden, encoder_outputs)
                top_char = prediction.argmax(dim=1).item()
                if top_char == tgt_vocab.char2idx[EOS_TOKEN]:
                    break
                decoded_chars.append(tgt_vocab.idx2char.get(top_char, ""))
                input_token = torch.tensor([top_char], dtype=torch.long).to(DEVICE)

            predicted = "".join(decoded_chars)
            if predicted == tgt_word:
                correct += 1
            total += 1

    return correct / total if total > 0 else 0


# ============================================================
# MAIN TRAINING SCRIPT
# ============================================================

def main():
    print("=" * 60)
    print("MozhiFlow — RNN Seq2Seq Transliteration Model Training")
    print("=" * 60)
    print(f"Device: {DEVICE}")

    # Create model directory
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Load data
    print("\n📂 Loading training data...")
    train_pairs = load_tsv_data(TRAIN_FILE)
    dev_pairs = load_tsv_data(DEV_FILE)
    test_pairs = load_tsv_data(TEST_FILE)
    print(f"   Train pairs: {len(train_pairs)} (with frequency weighting)")
    print(f"   Dev pairs:   {len(dev_pairs)}")
    print(f"   Test pairs:  {len(test_pairs)}")

    # Build vocabularies
    print("\n📝 Building character vocabularies...")
    src_vocab, tgt_vocab = build_vocabularies(train_pairs + dev_pairs)
    print(f"   Source (Latin) vocabulary: {src_vocab.n_chars} characters")
    print(f"   Target (Tamil) vocabulary: {tgt_vocab.n_chars} characters")

    # Save vocabularies
    src_vocab.save(os.path.join(MODEL_DIR, "src_vocab.json"))
    tgt_vocab.save(os.path.join(MODEL_DIR, "tgt_vocab.json"))

    # Create datasets and dataloaders
    train_dataset = TransliterationDataset(train_pairs, src_vocab, tgt_vocab)
    dev_dataset = TransliterationDataset(dev_pairs, src_vocab, tgt_vocab)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=0, pin_memory=True)
    dev_loader = DataLoader(dev_dataset, batch_size=BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, num_workers=0)

    # Build model
    print("\n🏗️  Building Seq2Seq model...")
    encoder = Encoder(src_vocab.n_chars, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT)
    decoder = Decoder(tgt_vocab.n_chars, EMBEDDING_DIM, HIDDEN_DIM, NUM_LAYERS, DROPOUT)
    model = Seq2Seq(encoder, decoder, DEVICE).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore PAD
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    # Training loop
    print(f"\n🚀 Starting training for {NUM_EPOCHS} epochs...")
    print("-" * 60)

    best_dev_loss = float("inf")
    start_time = time.time()

    for epoch in range(1, NUM_EPOCHS + 1):
        epoch_start = time.time()

        # Decay teacher forcing over time
        tf_ratio = max(0.2, TEACHER_FORCING_RATIO * (0.95 ** (epoch - 1)))

        train_loss = train_epoch(model, train_loader, optimizer, criterion, GRAD_CLIP, tf_ratio)
        dev_loss = evaluate(model, dev_loader, criterion)
        scheduler.step(dev_loss)

        epoch_time = time.time() - epoch_start
        elapsed = time.time() - start_time

        print(f"Epoch {epoch:3d}/{NUM_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Dev Loss: {dev_loss:.4f} | "
              f"TF: {tf_ratio:.2f} | "
              f"Time: {epoch_time:.1f}s | "
              f"Elapsed: {elapsed:.0f}s")

        # Save best model
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "encoder_state_dict": encoder.state_dict(),
                "decoder_state_dict": decoder.state_dict(),
                "src_vocab_size": src_vocab.n_chars,
                "tgt_vocab_size": tgt_vocab.n_chars,
                "embedding_dim": EMBEDDING_DIM,
                "hidden_dim": HIDDEN_DIM,
                "num_layers": NUM_LAYERS,
                "dropout": DROPOUT,
            }, os.path.join(MODEL_DIR, "rnn_transliteration_model.pth"))
            print(f"   ✅ Best model saved! (Dev Loss: {best_dev_loss:.4f})")

    print("-" * 60)
    total_time = time.time() - start_time
    print(f"\n⏱️  Total training time: {total_time:.0f}s ({total_time/60:.1f} min)")

    # Load best model for evaluation
    print("\n📊 Evaluating on test set...")
    checkpoint = torch.load(os.path.join(MODEL_DIR, "rnn_transliteration_model.pth"), map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Load raw test pairs (without frequency weighting for clean evaluation)
    raw_test_pairs = []
    with open(TEST_FILE, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                raw_test_pairs.append((parts[1].strip(), parts[0].strip()))

    word_accuracy = compute_word_accuracy(model, raw_test_pairs, src_vocab, tgt_vocab, max_samples=2000)
    print(f"   Word Accuracy (test): {word_accuracy:.2%}")

    # Show sample predictions
    print("\n📋 Sample Predictions:")
    print("-" * 60)
    samples = random.sample(raw_test_pairs, min(15, len(raw_test_pairs)))
    model.eval()
    with torch.no_grad():
        for src_word, tgt_word in samples:
            src_enc = src_vocab.encode(src_word, add_sos=False, add_eos=True)
            src_tensor = torch.tensor([src_enc], dtype=torch.long).to(DEVICE)
            encoder_outputs, hidden = model.encoder(src_tensor)
            input_token = torch.tensor([tgt_vocab.char2idx[SOS_TOKEN]], dtype=torch.long).to(DEVICE)
            decoded_chars = []
            for _ in range(MAX_SEQ_LEN):
                prediction, hidden, _ = model.decoder(input_token, hidden, encoder_outputs)
                top_char = prediction.argmax(dim=1).item()
                if top_char == tgt_vocab.char2idx[EOS_TOKEN]:
                    break
                decoded_chars.append(tgt_vocab.idx2char.get(top_char, ""))
                input_token = torch.tensor([top_char], dtype=torch.long).to(DEVICE)
            predicted = "".join(decoded_chars)
            match = "✅" if predicted == tgt_word else "❌"
            print(f"   {match} {src_word:25s} → {predicted:20s} (expected: {tgt_word})")

    # Save model config
    config = {
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "src_vocab_size": src_vocab.n_chars,
        "tgt_vocab_size": tgt_vocab.n_chars,
        "max_seq_len": MAX_SEQ_LEN,
        "best_dev_loss": best_dev_loss,
        "test_word_accuracy": word_accuracy,
        "num_epochs_trained": NUM_EPOCHS,
        "device_trained_on": str(DEVICE),
    }
    with open(os.path.join(MODEL_DIR, "model_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"\n✅ Training complete! Model saved to: {MODEL_DIR}")
    print(f"   - rnn_transliteration_model.pth")
    print(f"   - src_vocab.json")
    print(f"   - tgt_vocab.json")
    print(f"   - model_config.json")


if __name__ == "__main__":
    main()
