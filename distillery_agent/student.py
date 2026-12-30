"""The distilled FinBERT student, loaded for inference only.

The model class and the two loader fallbacks are adapted from the pipeline that trained it
(Ron074/distillery-news, code/train_student.py and code/m1_reproduce.py). They are copied rather than
imported because that file also carries the training loop and its data dependencies, none of which
the agent needs.

What is new here is the confidence score. The agent routes on it: a headline whose top
probability is low on any field goes to the LLM instead of being trusted. The training script only
ever kept the argmax, so this is the first place that number exists.

    from distillery_agent.student import StudentClassifier
    clf = StudentClassifier.load("checkpoints/student")
    clf.classify(["Acme Corp Withdraws Full-Year Guidance"])

`checkpoints/student` is the directory `train_student.py --save-dir` writes: `student.pt`,
`heads.json`, `meta.json` and the tokenizer files. Weights are git-ignored and never committed.

When `meta.json` is present, the encoder name and max token length come from it rather than from
the defaults below, and the weights are checked against its sha256 before loading. A checkpoint
trained with a different max length would otherwise load cleanly and truncate every headline
differently from how it was trained.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from . import taxonomy

# The encoder the student was fine-tuned from. The checkpoint stores only the fine-tuned weights,
# so the architecture is rebuilt from this name before they are loaded.
DEFAULT_ENCODER = "yiyanghkust/finbert-pretrain"
DEFAULT_MAX_LENGTH = 64  # train_student.py default; used only for a checkpoint with no meta.json

EXPECTED_HEADS = {
    "category": taxonomy.CATEGORIES,
    "materiality": taxonomy.MATERIALITY,
    "direction": taxonomy.DIRECTION,
}


def load_encoder(name: str):
    """yiyanghkust/finbert-pretrain omits `model_type` in its config, so AutoModel cannot
    dispatch. Fall back to BERT only once the config confirms a BERT architecture."""
    from transformers import AutoModel

    try:
        return AutoModel.from_pretrained(name)
    except ValueError:
        from transformers import BertConfig, BertModel

        config = BertConfig.from_pretrained(name)
        if not any(arch.startswith("Bert") for arch in (config.architectures or [])):
            raise
        return BertModel.from_pretrained(name)


def build_encoder_from_config(name: str):
    """The architecture without its pretrained weights. Loading a fine-tuned checkpoint overwrites
    every encoder weight anyway, so fetching the original 440 MB only to discard it is waste; the
    config alone (a few KB) is enough. Same BERT fallback as above, for the same missing key."""
    from transformers import AutoConfig, AutoModel

    try:
        config = AutoConfig.from_pretrained(name)
    except ValueError:
        from transformers import BertConfig

        config = BertConfig.from_pretrained(name)
        if not any(arch.startswith("Bert") for arch in (config.architectures or [])):
            raise
    return AutoModel.from_config(config)


def load_tokenizer(name_or_dir: str | Path):
    """Same checkpoint, second gap: it ships a bare vocab.txt with no tokenizer config."""
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(name_or_dir)
    except ValueError:
        from transformers import BertTokenizerFast

        return BertTokenizerFast.from_pretrained(name_or_dir)


class Student(nn.Module):
    """One shared encoder, three linear heads, mean-pooled over real tokens."""

    def __init__(self, encoder_name: str, heads: dict[str, list[str]], pretrained: bool = True):
        super().__init__()
        self.encoder = load_encoder(encoder_name) if pretrained else build_encoder_from_config(encoder_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({name: nn.Linear(hidden, len(values))
                                    for name, values in heads.items()})

    def forward(self, **enc):
        out = self.encoder(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        pooled = self.dropout(pooled)
        return {name: head(pooled) for name, head in self.heads.items()}


@dataclass(frozen=True)
class Prediction:
    labels: dict[str, str]        # field -> label, always from the taxonomy's allowed sets
    confidence: dict[str, float]  # field -> top softmax probability

    @property
    def min_confidence(self) -> float:
        """The routing signal: a headline is only as trustworthy as its least sure field."""
        return min(self.confidence.values())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class StudentClassifier:
    def __init__(self, model: Student, tokenizer, heads: dict[str, list[str]], device: str,
                 max_length: int = DEFAULT_MAX_LENGTH, meta: dict | None = None):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.heads = heads
        self.device = device
        self.max_length = max_length
        self.meta = meta or {}  # provenance of the run that produced these weights

    @classmethod
    def load(cls, checkpoint_dir: str | Path, encoder: str = DEFAULT_ENCODER,
             device: str | None = None, verify: bool = True) -> "StudentClassifier":
        checkpoint_dir = Path(checkpoint_dir)
        weights = checkpoint_dir / "student.pt"
        heads_file = checkpoint_dir / "heads.json"
        missing = [p.name for p in (weights, heads_file) if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"student checkpoint incomplete in {checkpoint_dir}: missing {', '.join(missing)}")

        heads = json.loads(heads_file.read_text(encoding="utf-8"))
        # A checkpoint trained on a different label set would load without complaint and return
        # labels the rest of the agent does not know. Refuse it here instead.
        if heads != EXPECTED_HEADS:
            raise ValueError("checkpoint heads do not match taxonomy.py; retrain or recopy taxonomy")

        meta_file = checkpoint_dir / "meta.json"
        meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
        if meta.get("label_sets") not in (None, heads):
            raise ValueError("meta.json label_sets disagree with heads.json; checkpoint is inconsistent")
        if verify and meta.get("sha256") and _sha256(weights) != meta["sha256"]:
            raise ValueError(f"{weights.name} does not match the sha256 in meta.json; "
                             "the copy is corrupt or belongs to a different run")
        encoder = meta.get("encoder", encoder)
        max_length = int(meta.get("max_length", DEFAULT_MAX_LENGTH))

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # strict=True (the default) is what makes pretrained=False safe: any encoder weight the
        # checkpoint failed to supply would raise here rather than stay randomly initialised.
        model = Student(encoder, heads, pretrained=False)
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        model.to(device)
        return cls(model, load_tokenizer(checkpoint_dir), heads, device, max_length, meta)

    @torch.no_grad()
    def logits(self, texts: list[str], batch_size: int = 32) -> dict[str, torch.Tensor]:
        """Raw head outputs, before softmax: {field: float tensor of shape (len(texts), n_labels)}.
        Calibration is fitted on these, and classify() is built on them."""
        chunks: dict[str, list[torch.Tensor]] = {name: [] for name in self.heads}
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt")
            enc = {k: v.to(self.device) for k, v in enc.items()}
            for name, z in self.model(**enc).items():
                chunks[name].append(z.float().cpu())
        return {name: (torch.cat(parts) if parts else torch.empty(0, len(self.heads[name])))
                for name, parts in chunks.items()}

    def classify(self, texts: list[str], batch_size: int = 32,
                 temperatures: dict[str, float] | None = None) -> list[Prediction]:
        """Labels plus the top probability per field. `temperatures` (from calibration.json)
        rescales confidence without changing any label: dividing logits by a positive constant
        never moves the argmax. Without it, confidence is the raw softmax, as before."""
        z = self.logits(texts, batch_size)
        temperatures = temperatures or {}
        probs = {name: torch.softmax(z[name] / float(temperatures.get(name, 1.0)), dim=-1)
                 for name in self.heads}
        results: list[Prediction] = []
        for row in range(len(texts)):
            labels, conf = {}, {}
            for name, values in self.heads.items():
                p, idx = probs[name][row].max(dim=-1)
                labels[name] = values[int(idx)]
                conf[name] = float(p)
            results.append(Prediction(labels, conf))
        return results
