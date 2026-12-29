"""Validated JSON presets and checkpoint model settings."""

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

BlockSize = Annotated[int, Field(strict=True, gt=0)]


class TransformerConfig(BaseModel):
    """Share Transformer settings across model families."""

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


class AutoregressiveConfig(TransformerConfig):
    """Predict the next token using causal attention."""

    type: Literal["autoregressive"] = "autoregressive"

    @property
    def max_targets_per_sample(self) -> int:
        """Every input predicts the next token, including the final input."""
        return self.context_length


class MixedBlockDiffusionConfig(TransformerConfig, frozen=True):
    """Train at sampled widths and validate and generate at one denoising width."""

    type: Literal["mixed_block_diffusion"] = "mixed_block_diffusion"
    noise_type: Literal["masked"] = "masked"
    tokens_per_block: int = Field(strict=True, gt=1)
    training_block_sizes: tuple[BlockSize, ...] = Field(min_length=1)

    @property
    def max_targets_per_sample(self) -> int:
        """The first block includes BOS or a carry token that is never predicted."""
        return self.context_length - 1

    @model_validator(mode="after")
    def validate_training_widths(self) -> Self:
        """Keep draws uniform and rounded training blocks within the context."""
        widths = self.training_block_sizes
        if len(set(widths)) != len(widths):
            raise ValueError("training_block_sizes must be unique")
        if any(self.context_length % width for width in widths):
            raise ValueError("training block sizes must divide context_length")
        if self.tokens_per_block not in widths:
            raise ValueError("Choose a training width above one for generation")
        return self


ModelConfig = Annotated[
    AutoregressiveConfig | MixedBlockDiffusionConfig,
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


class PredefinedSplit(BaseModel):
    """Name the held-out Lance sources belonging to a training source."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    validation: str = Field(min_length=1)
    test: str = Field(min_length=1)


class TrainingConfig(BaseModel):
    """Validate the model, data split, optimizer and schedule together."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tokenizer: UnicodeBPEConfig
    model: ModelConfig
    validation_fraction: float = Field(gt=0, lt=1)
    predefined_splits: dict[str, PredefinedSplit] = Field(default_factory=dict)
    precision: Literal["fp32", "bf16"]
    max_training_tokens: PositiveInt
    tokens_per_batch: PositiveInt
    seed: int = Field(ge=0, lt=2**63)
    learning_rate: PositiveFloat
    min_learning_rate: float = Field(ge=0)
    weight_decay: float = Field(ge=0)
    betas: tuple[Beta, Beta]
    warmup_tokens: int = Field(ge=0)
    eval_interval_tokens: PositiveInt
    max_grad_norm: PositiveFloat
    num_threads: PositiveInt
    frequency_exponent: float = Field(default=0, ge=0, le=1)
    token_mixture: dict[str, Annotated[float, Field(strict=True, gt=0)]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_split_sources(self) -> Self:
        """Require disjoint source roles, including across different datasets."""
        names = set()
        for training, split in self.predefined_splits.items():
            for name in (training, split.validation, split.test):
                if not name.strip() or name == "all" or name in names:
                    raise ValueError(f"Invalid or repeated split source: {name!r}")
                names.add(name)
        return self

    @model_validator(mode="after")
    def validate_training_settings(self) -> Self:
        """Require whole contexts per batch and a nonincreasing cosine decay."""
        if self.tokens_per_batch % self.model.context_length:
            raise ValueError(
                "tokens_per_batch must be a multiple of model.context_length"
            )
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate exceeds learning_rate")
        return self
