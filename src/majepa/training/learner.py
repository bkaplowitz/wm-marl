"""One replay update followed by policy and critic updates in imagination."""

from copy import deepcopy

import torch

from ..models.predictive import initialize
from .imagination import actor_loss, critic_loss, rollout
from .world import world_loss


def configure(seed, *, tf32=False):
    """Set before creating models. Simulator, replay and policy draws have separate RNGs."""
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    # All empty buffers are fully overwritten by RNG draws or replay copies.
    # Avoid a redundant device-wide fill for each allocation.
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32


def _step(module, optimizer, limit):
    grad = torch.nn.utils.clip_grad_norm_(module.parameters(), limit)
    optimizer.step()
    return grad


class Learner:
    def __init__(
        self, config, obs_shape, actions, seed, device="cpu", *, graphs=True, bf16=False
    ):
        self.config = config
        self.device = torch.device(device)
        cuda = self.device.type == "cuda"
        self.graphs = cuda and graphs
        self.bf16 = bf16
        if cuda and bf16 and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("BF16 training requires native BF16 support. Use --fp32.")
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.world, self.actor, self.critic = (
            m.to(self.device) for m in initialize(config, obs_shape, actions, seed)
        )
        self.target = (
            deepcopy(self.world.encoder).requires_grad_(False)
            if config.prediction in ("hybrid", "ema")
            else None
        )
        options = dict(fused=cuda, capturable=cuda)
        self.world_opt = torch.optim.Adam(
            self.world.parameters(), lr=config.world_lr, eps=config.world_eps, **options
        )
        self.actor_opt = torch.optim.Adam(
            self.actor.parameters(), lr=config.policy_lr, **options
        )
        self.critic_opt = torch.optim.Adam(
            self.critic.parameters(), lr=config.value_lr, **options
        )
        self.step = 0
        self.graph = None
        if self.graphs:
            self.stream = torch.cuda.Stream(device=self.device)

    def update(self, batch):
        """Capture after three real updates. Capture records work, replay executes it once."""
        if not self.graphs:
            metrics = self._update(batch)
        elif self.step < 3:
            caller = torch.cuda.current_stream(self.device)
            self.stream.wait_stream(caller)
            with torch.cuda.stream(self.stream):
                metrics = self._update(batch)
            caller.wait_stream(self.stream)
        else:
            if self.graph is None:
                self.inputs = {k: torch.empty_like(x) for k, x in batch.items()}
                self.graph = torch.cuda.CUDAGraph()
                self.graph.register_generator_state(self.generator)
                with torch.cuda.graph(self.graph, stream=self.stream):
                    self.metrics = self._update(self.inputs)
            if self.inputs.keys() != batch.keys():
                raise ValueError("Replay fields changed after CUDA graph capture")
            for key, dst in self.inputs.items():
                src = batch[key]
                if src.shape != dst.shape or src.dtype != dst.dtype:
                    raise ValueError(f"Replay shape or dtype changed for {key}")
                dst.copy_(src, non_blocking=True)
            self.graph.replay()
            metrics = self.metrics
        self.step += 1
        return metrics

    def autocast(self):
        # Each forward gets a fresh scope. Never reuse lower-precision weights
        # across a parameter update or a switch from no_grad to training.
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16)

    def _update(self, batch):
        c = self.config
        self.world_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        with self.autocast():
            loss, metrics = world_loss(
                c, self.world, self.critic, self.actor, self.target, batch, self.generator
            )
        loss.backward()
        metrics["world_grad"] = _step(self.world, self.world_opt, 1000)
        with torch.no_grad():
            if self.target is not None:
                torch._foreach_lerp_(
                    list(self.target.parameters()), list(self.world.encoder.parameters()), c.ema
                )
            # Roll out with the new world and pre-update critic. Delaying the replay
            # critic step until here avoids maintaining an identical target network.
            with self.autocast():
                imagined = rollout(
                    c, self.world, self.actor, self.critic, batch, self.generator
                )
        _step(self.critic, self.critic_opt, 100)

        policy_losses, value_losses = [], []
        for _ in range(c.epochs):
            self.actor_opt.zero_grad(set_to_none=True)
            with self.autocast():
                pi = actor_loss(self.actor, imagined)
            pi.backward()
            _step(self.actor, self.actor_opt, 100)
            policy_losses.append(pi.detach())

            self.critic_opt.zero_grad(set_to_none=True)
            with self.autocast():
                value = critic_loss(c, self.critic, imagined)
            value.backward()
            _step(self.critic, self.critic_opt, 100)
            value_losses.append(value.detach())

        metrics.update(
            actor=torch.stack(policy_losses).mean(), critic=torch.stack(value_losses).mean()
        )
        return {k: v.detach() for k, v in metrics.items()}
