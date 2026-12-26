"""Save and load a run's shared tokenizer, configuration and model snapshots."""

import json
from pathlib import Path
from typing import Self

from safetensors.torch import load_file, save_file

from silt.config import LanguageModelConfig, TrainingConfig
from silt.models import LanguageModel
from silt.tokenizers import (
    CharacterTokenizer,
    Tokenizer,
    load_tokenizer,
    save_tokenizer,
    tokenizer_from_state,
)


def save_checkpoint(path: Path, model: LanguageModel, step: int) -> None:
    """Save weights and step atomically, writing tied embeddings only once."""
    state = model.state_dict()
    if model.tie_word_embeddings:
        del state["lm_head.weight"]
    weights = {k: v.cpu().contiguous() for k, v in state.items()}
    tmp = path.with_suffix(".tmp")
    save_file(weights, tmp, metadata={"step": str(step)})
    tmp.replace(path)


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
        """Open a run, including older layouts with tokenizer data in config.json."""
        self.run = run
        settings = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if "config" in settings:
            self._weights = run
            self.model_config = LanguageModelConfig.model_validate(settings["config"])
            self.tokenizer = (
                tokenizer_from_state(settings["tokenizer"])
                if "tokenizer" in settings
                else CharacterTokenizer(settings["chars"])
            )
        else:
            self._weights = run / "checkpoints"
            self.tokenizer = load_tokenizer(run / "tokenizer.json")
            self.model_config = LanguageModelConfig(
                **settings["model"], vocab_size=self.tokenizer.vocab_size
            )
        if self.tokenizer.vocab_size != self.model_config.vocab_size:
            raise ValueError("Checkpoint vocabulary size mismatch")

    def _path(self, name: str) -> Path:
        """Resolve the requested weight file inside this run."""
        if name not in ("best", "last"):
            raise ValueError("Choose best or last checkpoint")
        return self._weights / f"{name}.safetensors"

    def save_model(self, model: LanguageModel, *, name: str, step: int) -> None:
        """Replace one snapshot without touching the fitted tokenizer."""
        save_checkpoint(self._path(name), model, step)

    def load_model(self, name: str = "best") -> LanguageModel:
        """Build the model from the saved configuration and selected weights."""
        model = LanguageModel(self.model_config)
        model.load_checkpoint_weights(load_file(self._path(name)))
        return model

    def log_metrics(self, record: dict) -> None:
        """Append a single validation record to the run log."""
        line = json.dumps(record, allow_nan=False)
        with (self.run / "metrics.jsonl").open("a", encoding="utf-8") as log:
            print(line, file=log)
        print(line, flush=True)
