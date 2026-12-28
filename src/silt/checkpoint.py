"""Save and load a run's shared tokenizer, configuration and model snapshots."""

import json
from pathlib import Path
from typing import Self

from pydantic import TypeAdapter
from safetensors.torch import load_file, save_file

from silt.config import ModelConfig, TrainingConfig
from silt.models import LanguageModel, build_model
from silt.tokenizers import Tokenizer, load_tokenizer, save_tokenizer


def save_checkpoint(path: Path, model: LanguageModel, step: int) -> None:
    """Save weights and step atomically, writing tied embeddings only once."""
    state = model.state_dict()
    if model.config.tie_word_embeddings:
        del state["lm_head.weight"]
    weights = {k: v.cpu().contiguous() for k, v in state.items()}
    tmp = path.with_suffix(".tmp")
    save_file(weights, tmp, metadata={"step": str(step)})
    tmp.replace(path)


def load_checkpoint(path: Path, model: LanguageModel) -> None:
    """Load a snapshot strictly and supply the shared projection when tied."""
    weights = load_file(path)
    if model.config.tie_word_embeddings:
        if "lm_head.weight" in weights:
            raise ValueError("Unexpected independent LM head for a tied model")
        weights["lm_head.weight"] = weights["token_embedding.weight"]
    model.load_state_dict(weights)


class CheckpointManager:
    """Share one tokenizer and model configuration across best and last weights."""

    @classmethod
    def create(
        cls, run: Path, config: TrainingConfig, tokenizer: Tokenizer, metadata: dict
    ) -> Self:
        """Initialize a fresh run. Never overwrite an existing output directory."""
        run.mkdir(parents=True, exist_ok=False)
        (run / "checkpoints").mkdir()
        (run / "config.json").write_text(
            config.model_dump_json(indent=2), encoding="utf-8"
        )
        (run / "metadata.json").write_text(
            json.dumps(metadata, default=str, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        save_tokenizer(tokenizer, run / "tokenizer.json")
        return cls(run)

    def __init__(self, run: Path) -> None:
        """Load the model and vocabulary settings independently of training options."""
        self.run = run
        config = json.loads((run / "config.json").read_bytes())
        self.model_config = TypeAdapter(ModelConfig).validate_python(config["model"])
        self.tokenizer = load_tokenizer(run / "tokenizer.json")

    def _path(self, name: str) -> Path:
        """Resolve the requested weight file inside this run."""
        if name not in ("best", "last"):
            raise ValueError("Choose best or last checkpoint")
        return self.run / "checkpoints" / f"{name}.safetensors"

    def save_model(self, model: LanguageModel, *, name: str, step: int) -> None:
        """Replace one snapshot without touching the fitted tokenizer."""
        save_checkpoint(self._path(name), model, step)

    def load_model(self, name: str = "best") -> LanguageModel:
        """Build the model from the saved configuration and selected weights."""
        model = build_model(self.model_config, vocab_size=self.tokenizer.vocab_size)
        load_checkpoint(self._path(name), model)
        return model

    def log_metrics(self, record: dict) -> None:
        """Append a single validation record to the run log."""
        line = json.dumps(record, allow_nan=False)
        with (self.run / "metrics.jsonl").open("a", encoding="utf-8") as log:
            print(line, file=log)
        print(line, flush=True)
