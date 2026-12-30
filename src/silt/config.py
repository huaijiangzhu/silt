"""Validated JSON presets and checkpoint model settings."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    model_validator,
)

Seed = Annotated[int, Field(ge=0, lt=2**63, strict=True)]
BlockSize = Annotated[int, Field(strict=True, gt=0)]


class ModelConfig(BaseModel):
    """Describe the language model independently of the training objective."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    n_layer: PositiveInt
    n_head: PositiveInt
    n_embd: PositiveInt
    dropout: float = Field(ge=0, lt=1)
    tie_word_embeddings: StrictBool = True
    attention_dropout: Literal[0.0] = 0.0
    context_length: PositiveInt
    rope_theta: float = Field(default=10_000.0, gt=1, strict=True)

    @model_validator(mode="after")
    def validate_heads(self) -> Self:
        """Split heads evenly and keep rotary channel pairs within each head."""
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if (self.n_embd // self.n_head) % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        return self


class NextTokenPredictionConfig(BaseModel, frozen=True, extra="forbid"):
    """Predict the next token at every input position."""

    type: Literal["next_token_prediction"] = "next_token_prediction"


class MaskedBlockDenoisingConfig(BaseModel, frozen=True, extra="forbid"):
    """Mix clean next-token prediction at width one with wider masked blocks."""

    type: Literal["masked_block_denoising"] = "masked_block_denoising"
    block_sizes: tuple[BlockSize, ...] = Field(min_length=1)
    noise_seed: Seed

    @model_validator(mode="after")
    def validate_block_sizes(self) -> Self:
        """Give each distinct width equal probability and include a denoising task."""
        if len(set(self.block_sizes)) != len(self.block_sizes):
            raise ValueError("block_sizes must be unique")
        if max(self.block_sizes) == 1:
            raise ValueError("Masked block denoising requires a width above one")
        return self


ObjectiveConfig = Annotated[
    NextTokenPredictionConfig | MaskedBlockDenoisingConfig,
    Field(discriminator="type"),
]


Beta = Annotated[float, Field(ge=0, lt=1)]


class UnicodeBPEConfig(BaseModel):
    """Set the vocabulary cap and fraction of training graphemes to retain."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["unicode_bpe"]
    vocab_size: int = Field(gt=260)
    character_coverage: float = Field(gt=0, le=1)
    preserve_emoji: StrictBool = False


class RandomSplitConfig(BaseModel):
    """Select a reproducible holdout independently of training randomness."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    type: Literal["random"]
    validation_fraction: float = Field(gt=0, lt=1, strict=True)
    seed: Seed


class PredefinedSplitConfig(BaseModel):
    """Use published labels, optionally splitting unlabeled documents separately."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["predefined"]
    unassigned: RandomSplitConfig | None = None


SplitConfig = Annotated[
    PredefinedSplitConfig | RandomSplitConfig, Field(discriminator="type")
]


class TokenizerTrainingConfig(BaseModel):
    """Fit a vocabulary on the training texts selected by this split policy."""

    model_config = ConfigDict(extra="forbid")
    tokenizer: UnicodeBPEConfig
    split: SplitConfig


class AllDocumentsConfig(BaseModel, frozen=True, extra="forbid"):
    """Keep every training row, including copies of the same text."""

    type: Literal["all"] = "all"


class DuplicateDownsamplingConfig(BaseModel, frozen=True, extra="forbid"):
    """Discount exact copies within one training source."""

    type: Literal["downsample_duplicates"] = "downsample_duplicates"
    exponent: float = Field(gt=0, le=1, strict=True)


SelectionPolicy = Annotated[
    AllDocumentsConfig | DuplicateDownsamplingConfig, Field(discriminator="type")
]


class DocumentSelectionConfig(BaseModel, frozen=True, extra="forbid"):
    """Choose rows within each source independently of its target token share."""

    default: SelectionPolicy
    by_source: dict[str, SelectionPolicy] = Field(default_factory=dict)


class TrainingSeeds(BaseModel):
    """Set reproducible random streams independently of the data split."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    model: Seed
    data_loader: Seed
    source_selection: Seed
    document_order: Seed


class TrainingConfig(BaseModel):
    """Validate the model, data split, optimizer and schedule together."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tokenizer: Path
    model: ModelConfig
    objective: ObjectiveConfig
    split: SplitConfig
    precision: Literal["fp32", "bf16"]
    max_training_tokens: PositiveInt
    tokens_per_batch: int = Field(gt=0, strict=True)
    seeds: TrainingSeeds
    learning_rate: PositiveFloat
    min_learning_rate: float = Field(ge=0)
    weight_decay: float = Field(ge=0)
    betas: tuple[Beta, Beta]
    warmup_tokens: int = Field(ge=0)
    eval_interval_tokens: PositiveInt
    max_grad_norm: PositiveFloat
    num_threads: PositiveInt
    tokenization_workers: int = Field(gt=0, strict=True)
    documents_per_tokenization_batch: int = Field(gt=0, strict=True)
    prefetch_depth: int = Field(ge=0, strict=True)
    document_selection: DocumentSelectionConfig
    token_mixture: dict[str, Annotated[float, Field(strict=True, gt=0)]] = Field(
        default_factory=dict
    )

    @property
    def max_targets_per_sample(self) -> int:
        """Reserve the first position for BOS or a carry token when denoising."""
        if isinstance(self.objective, MaskedBlockDenoisingConfig):
            return self.model.context_length - 1
        return self.model.context_length

    @model_validator(mode="after")
    def validate_block_alignment(self) -> Self:
        """Keep rounded blocks, including their conditioning token, in context."""
        if isinstance(self.objective, MaskedBlockDenoisingConfig) and any(
            self.model.context_length % width for width in self.objective.block_sizes
        ):
            raise ValueError("block_sizes must divide model.context_length")
        return self

    @property
    def training_steps(self) -> int:
        """Include the full batch that reaches or crosses the target budget."""
        return (self.max_training_tokens - 1) // self.tokens_per_batch + 1

    @model_validator(mode="after")
    def validate_learning_rates(self) -> Self:
        """Keep the cosine decay nonincreasing."""
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate exceeds learning_rate")
        return self
