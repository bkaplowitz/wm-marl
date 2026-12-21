import torch

from majepa.training.imagination import imagined_mask


def test_threshold_includes_half_probability_and_preserves_absorbing_death():
    logits = torch.tensor([[0, -0.01, 0.01], [-0.01, 1, 1], [1, 1, 1]], dtype=torch.bfloat16)
    alive = torch.tensor([True, True, False])
    expected = torch.tensor([[0, 1, 0, 1], [1, 0, 0, 0], [1, 0, 0, 0]], dtype=torch.bool)
    for seed in (3, 9):
        key = torch.Generator().manual_seed(seed)
        mask, live = imagined_mask(logits, alive, key, deterministic=True)
        assert torch.equal(mask, expected)
        assert torch.equal(live, expected[:, 1])


def test_both_modes_keep_the_original_sampling_stream():
    logits = torch.linspace(-1, 1, 24).reshape(2, 3, 4)
    alive = torch.ones(2, 3, dtype=torch.bool)
    sample, threshold, reference = (torch.Generator().manual_seed(7) for _ in range(3))
    for _ in range(4):
        allowed = torch.rand(logits.shape, generator=reference) < logits.sigmoid()
        mask, live = imagined_mask(logits, alive, sample)
        assert torch.equal(live, allowed[..., 0])
        assert torch.equal(mask[..., 0], ~live)
        assert torch.equal(mask[..., 1:], allowed & live[..., None])
        imagined_mask(logits, alive, threshold, deterministic=True)
    assert torch.equal(sample.get_state(), reference.get_state())
    assert torch.equal(threshold.get_state(), reference.get_state())
