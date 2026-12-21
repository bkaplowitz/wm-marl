"""All model and optimization settings for the predictive learner."""

import math
from dataclasses import dataclass

# Defaults for standalone use. The ablation overrides them with matched encoder gradients.
REGULARIZERS = {
    "sigreg": 0.05,
    "svreg": 4.36,
    "vcreg": 0.51,
    "visreg": 1.88,
    "tcsigreg": 0.09,
    "disreg": 1.0,
    "none": 0.0,
}
PREDICTIONS = ("hybrid", "ema", "detached", "joint")
REPLAY_WEIGHTINGS = ("cumulative", "uniform", "one_step")


@dataclass(frozen=True)
class Config:
    hidden: int = 512
    embed: int = 1024
    factors: int = 32
    classes: int = 32
    width: int = 256
    heads: int = 8
    depth: int = 3
    projections: int = 256
    burn: int = 4
    length: int = 64
    batch_size: int = 16
    horizon: int = 4
    epochs: int = 5
    imag_action_samples: int = 2
    gamma: float = 0.99
    lam: float = 0.95
    ema: float = 0.01
    world_lr: float = 1e-4
    world_eps: float = 1e-5
    policy_lr: float = 3e-5
    value_lr: float = 3e-5
    regularizer: str = "sigreg"
    reg_weight: float | None = None
    separate_attention: bool = False
    prediction: str = "hybrid"
    dyn_weight: float | None = None
    rep_weight: float = 0.1
    replay_weighting: str = "cumulative"
    deterministic_mask: bool = False
    two_step: bool = False
    imagine_from_burn_in: bool = False

    def __post_init__(self):
        if self.replay_weighting not in REPLAY_WEIGHTINGS:
            raise ValueError(f"Unknown replay weighting: {self.replay_weighting}")
        if self.prediction not in PREDICTIONS:
            raise ValueError(f"Unknown prediction objective: {self.prediction}")
        if self.imag_action_samples not in (1, 2):
            raise ValueError("imag_action_samples must be 1 or 2")
        if self.two_step and (self.prediction != "ema" or self.length < 3):
            raise ValueError("Two-step prediction requires EMA targets and at least three rows")
        for weight in (self.dyn_weight, self.rep_weight):
            if weight is not None and (not math.isfinite(weight) or weight < 0):
                raise ValueError("KL weights must be finite and nonnegative")
        if not math.isfinite(self.world_eps) or self.world_eps <= 0:
            raise ValueError("World Adam epsilon must be finite and positive")
        if self.regularizer not in REGULARIZERS:
            raise ValueError(f"Unknown regularizer: {self.regularizer}")
        if self.reg_weight is None:
            object.__setattr__(self, "reg_weight", REGULARIZERS[self.regularizer])
        if not math.isfinite(self.reg_weight) or self.reg_weight < 0:
            raise ValueError("Regularization weight must be finite and nonnegative")
        if (self.regularizer == "none") != (self.reg_weight == 0):
            raise ValueError("Use regularizer='none' for zero weight")
        sizes = (
            self.hidden,
            self.embed,
            self.factors,
            self.classes,
            self.width,
            self.heads,
            self.depth,
            self.projections,
            self.batch_size,
            self.horizon,
            self.epochs,
        )
        if min(sizes) < 1 or self.length < 2 or self.burn < 0:
            raise ValueError("Invalid model or replay dimensions")
        if self.hidden % self.heads or self.width % self.heads:
            raise ValueError("Both attention widths must be divisible by heads")

    @property
    def sequence(self):
        return self.burn + self.length

    @property
    def imagination_start(self):
        return 0 if self.imagine_from_burn_in else self.burn

    @property
    def stochastic(self):
        return self.factors * self.classes
