"""Check actual predictive updates on CPU and, when available, CUDA."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pytest
import torch

from majepa.config import Config
from majepa.models import predictive as model
from majepa.training.learner import Learner, configure


def test_predictive_device_parity():
    configure(12)
    c = Config(hidden=16, embed=32, heads=2, factors=4, classes=4, width=16, depth=1)

    def run(device):
        rng = np.random.default_rng(5)
        world, actor, critic = model.initialize(c, (9,), 4, seed=12)
        with torch.no_grad():
            w = rng.standard_normal((model.BINS, c.width), dtype=np.float32)
            critic.out[-1].weight.copy_(torch.from_numpy(w * c.width**-0.5))
        world.to(device)
        actor.to(device)
        critic.to(device)
        h = torch.from_numpy(rng.standard_normal((3, c.hidden), dtype=np.float32)).to(device)
        z = model.onehot(
            torch.from_numpy(rng.integers(c.classes, size=(3, c.factors))), c.classes
        )
        action = model.onehot(torch.tensor([2, 3, 0]), 4).to(device)
        mask = torch.tensor(
            [[0, 1, 1, 1], [0, 0, 1, 1], [1, 0, 0, 0]], dtype=torch.bool, device=device
        )
        live = ~mask[:, 0]
        goal = torch.from_numpy(rng.standard_normal((3, c.embed), dtype=np.float32)).to(device)

        def forward():
            history = model.advance(world, (h, z.flatten(1).to(device)), action)
            embedding, _ = model.predict(c, world, history, action, live)
            probs = model.read(c, world, embedding, history)
            # Modes separate small numerical differences from sampling noise.
            latent = model.onehot(probs.argmax(-1), c.classes).flatten(1)
            features = torch.cat((history, latent), -1)
            logits = critic(features, live)
            logp = model.policy(actor, features, mask)
            return embedding, logits, logp

        before = forward()
        (before[0] - goal).square().mean().backward()
        with torch.no_grad():
            for param in world.parameters():
                if param.grad is not None:
                    param.add_(param.grad, alpha=-0.05)
            result = (*before, *forward(), world.action_token.grad)
        return [t.detach().cpu() for t in result]

    reference = run("cpu")
    # Frozen JAX 0.4.36 outputs for these fixed inputs. Comparing two Torch
    # devices alone would miss a shared regression introduced by the port.
    for actual, expected in (
        (reference[0][:, 0], [-0.6935682, -0.36536926, -0.9621512]),
        (reference[1][:, 0], [0.29575828, 0.23032792, 0.10023794]),
        (reference[2][:2, -1], [-1.0943128, -0.6953343]),
        (reference[-1][:, 0], [0.01992692, 0.0, -0.00375745, 0.02781232]),
    ):
        torch.testing.assert_close(actual, torch.tensor(expected), rtol=2e-4, atol=2e-5)
    assert not torch.allclose(reference[0], reference[3])
    for device in [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]:
        result = run(device)
        for actual, expected in zip(result, reference):
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
        for index in (2, 5):
            assert torch.equal(result[index].argmax(-1), reference[index].argmax(-1))


def vector_batch(c, agents, features, actions, device):
    size = (c.sequence, c.batch_size, agents)
    generator = torch.Generator().manual_seed(7)
    flags = torch.zeros(*size[:2], 1, dtype=torch.bool)
    legal = torch.ones(*size, actions, dtype=torch.bool)
    legal[..., 0] = False
    data = dict(
        obs=torch.randn(*size, features, generator=generator),
        avail_actions=legal,
        agent_mask=torch.ones(*size, 1, dtype=torch.bool),
        rewards=torch.rand(*size, 1, generator=generator),
        action=torch.randint(1, actions, size, generator=generator, dtype=torch.int32),
        logp=-legal.sum(-1).float().log(),
        is_first=flags.clone(),
        truncated=flags.clone(),
        terminated=flags.clone(),
    )
    data["terminated"][2] = True
    data["is_first"][3] = True
    return {k: t.to(device) for k, t in data.items()}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize(
    "bf16,separate,prediction,weighting,mask,two_step",
    [
        (False, False, "hybrid", "cumulative", False, False),
        (True, False, "hybrid", "cumulative", False, False),
        (True, True, "hybrid", "cumulative", False, False),
        (True, False, "ema", "cumulative", False, False),
        (True, False, "ema", "uniform", False, False),
        (True, False, "ema", "one_step", False, False),
        (True, False, "ema", "one_step", True, False),
        (True, False, "ema", "one_step", False, True),
        (True, False, "ema", "one_step", True, True),
    ],
)
def test_graph_matches_eager_with_fresh_randomness(
    bf16, separate, prediction, weighting, mask, two_step
):
    if bf16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        pytest.skip("requires native BF16")
    configure(7)
    c = Config(
        hidden=32,
        embed=64,
        heads=2,
        factors=4,
        classes=4,
        width=32,
        depth=1,
        projections=16,
        separate_attention=separate,
        prediction=prediction,
        replay_weighting=weighting,
        deterministic_mask=mask,
        two_step=two_step,
        dyn_weight=1.0 if prediction == "ema" else None,
        burn=1,
        length=6,
        batch_size=2,
        horizon=2,
        epochs=2,
    )
    batch = vector_batch(c, 3, 9, 4, "cuda")
    # A dead agent and a new episode in the same replay window exercise both masks.
    batch["obs"][1:3, 0, 0] = 0
    batch["agent_mask"][1:3, 0, 0] = False
    batch["avail_actions"][1:3, 0, 0] = False
    batch["avail_actions"][1:3, 0, 0, 0] = True
    batch["action"][2, 0, 0] = 0
    batch["logp"][2, 0, 0] = 0
    eager, graph = (Learner(c, (9,), 4, 7, "cuda", graphs=b, bf16=bf16) for b in (False, True))
    for _ in range(6):
        batch["obs"].add_(0.03).masked_fill_(~batch["agent_mask"], 0)
        previous = graph.generator.get_state()
        expected = eager.update(batch)
        actual = graph.update(batch)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert not torch.equal(previous, graph.generator.get_state())
        assert torch.equal(eager.generator.get_state(), graph.generator.get_state())
    assert graph.graph is not None
    for name in ("world", "actor", "critic", "target", "world_opt", "actor_opt", "critic_opt"):
        torch.testing.assert_close(
            getattr(eager, name).state_dict(), getattr(graph, name).state_dict(), rtol=0, atol=0
        )
