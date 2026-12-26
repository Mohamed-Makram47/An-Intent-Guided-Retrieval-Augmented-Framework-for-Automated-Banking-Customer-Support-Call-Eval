"""
Predicts what the customer wants: one of 78 banking intents, and its broader category (10).
"""

import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# Used when the weights or the tokenizer are not in the local folder
_HF_MODEL_ID = "Mohamed-Makram77/hierarchical-issue_classification_model"

_DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "model",
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DualHeadClassifier(nn.Module):
    """One RoBERTa encoder with two outputs: the broad category and the exact intent."""

    def __init__(
        self,
        model_name: str = "roberta-base",
        num_coarse: int = 10,
        num_fine: int = 78,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size

        self.coarse_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_coarse),
        )

        self.fine_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, num_fine),
        )

        self.coarse_to_fine = nn.Linear(num_coarse, num_fine, bias=False)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]

        coarse_logits = self.coarse_head(cls)
        coarse_probs = F.softmax(coarse_logits, dim=-1)

        fine_logits = self.fine_head(cls) + self.coarse_to_fine(coarse_probs)

        return coarse_logits, fine_logits


def load_classifier(model_dir: str | None = None):
    """
    Load the model, the tokenizer and the label names.

    If dual_head_model.pt is missing, the weights are downloaded from Hugging Face. The two
    label files (id2fine.json, id2coarse.json) are never downloaded, so they must be in model/.
    """
    model_dir = model_dir or _DEFAULT_MODEL_DIR
    model_path = Path(model_dir)

    with open(model_path / "id2fine.json", encoding="utf-8") as f:
        id2fine: dict[str, str] = json.load(f)
    with open(model_path / "id2coarse.json", encoding="utf-8") as f:
        id2coarse: dict[str, str] = json.load(f)

    tokenizer_dir = model_path / "tokenizer"
    if tokenizer_dir.exists() and tokenizer_dir.is_dir():
        print(f"[classifier] Loading tokenizer from local dir: {tokenizer_dir}")
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    elif (model_path / "tokenizer.json").exists():
        print(f"[classifier] Loading tokenizer from: {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    else:
        print(f"[classifier] Loading tokenizer from HuggingFace: {_HF_MODEL_ID}")
        tokenizer = AutoTokenizer.from_pretrained(_HF_MODEL_ID)

    model = DualHeadClassifier(num_coarse=10, num_fine=78)

    local_pt = model_path / "dual_head_model.pt"
    if local_pt.exists():
        print(f"[classifier] Loading weights from local: {local_pt}")
        state_dict = torch.load(str(local_pt), map_location=DEVICE)
    else:
        weights_url = (
            f"https://huggingface.co/{_HF_MODEL_ID}/resolve/main/dual_head_model.pt"
        )
        print(f"[classifier] Downloading weights from: {weights_url}")
        state_dict = torch.hub.load_state_dict_from_url(
            weights_url, map_location=DEVICE
        )

    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()
    print(f"[classifier] Model loaded on {DEVICE}  (OK)")

    return model, tokenizer, id2fine, id2coarse


def classify(
    text: str,
    model: DualHeadClassifier,
    tokenizer,
    id2fine: dict[str, str],
    id2coarse: dict[str, str],
) -> dict:
    """Predict the intent of one sentence. "confidence" is the probability of the chosen intent."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        padding=True,
    )
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

    with torch.no_grad():
        coarse_logits, fine_logits = model(**inputs)

    coarse_id = coarse_logits.argmax(dim=-1).item()
    fine_id = fine_logits.argmax(dim=-1).item()
    
    fine_probs = F.softmax(fine_logits, dim=-1)
    confidence = fine_probs[0, fine_id].item()

    return {
        "coarse_id": coarse_id,
        "coarse_label": id2coarse[str(coarse_id)],
        "fine_id": fine_id,
        "fine_label": id2fine[str(fine_id)],
        "confidence": round(confidence, 4),
    }


class ClassifierPipeline:
    """Loads the model once, then classifies as many sentences as you need: pipe("I lost my card.")"""

    def __init__(self, model_dir: str | None = None):
        self.model, self.tokenizer, self.id2fine, self.id2coarse = load_classifier(
            model_dir
        )

    def __call__(self, text: str) -> dict:
        return classify(text, self.model, self.tokenizer, self.id2fine, self.id2coarse)


# Quick check that the model loads and gives sensible answers
if __name__ == "__main__":
    pipe = ClassifierPipeline()

    test_texts = [
        "My card was declined at the grocery store today and I don't know why.",
        "I need to change my PIN number please.",
        "Why was I charged a fee for the ATM withdrawal?",
        "I want to cancel my account.",
        "How do I top up my balance using a bank transfer?",
    ]

    for text in test_texts:
        result = pipe(text)
        print(
            f"  [{result['coarse_label']:>28}]  "
            f"{result['fine_label']:<40}  <-  \"{text[:60]}...\""
        )
