import numpy as np
import pytest

from majepa.replay import Replay


def row(t, worker=0):
    return {
        "obs": np.full((2, 3), 100 * worker + t, np.float32),
        "avail_actions": np.ones((2, 4), bool),
        "agent_mask": np.ones((2, 1), bool),
        "rewards": np.full((2, 1), t, np.float32),
        "is_first": np.array([t == 0]),
        "terminated": np.array([False]),
        "truncated": np.array([False]),
        "action": np.array([worker, t % 4], np.int32),
        "logp": np.full(2, -t, np.float32),
        "log_battle_won": False,
    }


def test_unfinished_sequences_and_seed_isolation():
    a, b = (Replay(capacity=24, workers=2, seed=7) for _ in range(2))
    for replay in (a, b):
        for t in range(6):
            assert not replay.ready(t + 1)
            replay.add([row(t, 0), row(t, 1)])
        assert replay.ready(6)
    sample = a.sample(16, 4)
    a.sample(2, 3)
    repeat = b.sample(16, 4)
    assert sample["obs"].shape == (4, 16, 2, 3)
    assert "log_battle_won" not in sample
    for key in sample:
        np.testing.assert_array_equal(sample[key], repeat[key])
    np.testing.assert_array_equal(sample["is_first"], sample["rewards"][:, :, 0] == 0)


def test_wrap_retains_only_complete_worker_windows():
    replay = Replay(capacity=8, workers=3, seed=42)
    for t in range(23):
        replay.add([row(t, worker) for worker in range(3)])
    # At t=20 only workers 1 and 2 are still resident.
    assert not replay.ready(4)
    sample = replay.sample(64, 3)
    obs = sample["obs"][..., 0, 0]
    assert set(obs[0]) == {120, 220}
    assert np.all(np.diff(obs, axis=0) == 1)
    np.testing.assert_array_equal(sample["action"][..., 0], obs // 100)
    np.testing.assert_array_equal(sample["logp"][..., 0], -(obs % 100))


@pytest.mark.parametrize("end", ["terminated", "truncated"])
def test_episode_join_keeps_arrival_flags_and_rewards(end):
    replay = Replay(capacity=4, workers=1, seed=9)
    for t in [0, 1, 0, 1]:
        replay.add([{**row(t), end: np.array([t == 1])}])
    sample = replay.sample(1, 4)
    np.testing.assert_array_equal(sample[end].ravel(), [False, True, False, True])
    np.testing.assert_array_equal(sample["is_first"].ravel(), [True, False, True, False])
    np.testing.assert_array_equal(sample["rewards"][:, 0, 0, 0], [0, 1, 0, 1])


def test_uniform_episode_then_offset_and_packed_restarts():
    def sample():
        replay = Replay(7, 1, seed=17, sampling="episode")
        replay.add([row(0)])
        assert not replay.ready(9)
        replay.add([{**row(1), "terminated": np.array([True])}])
        assert replay.ready(9)
        for t in range(5):
            replay.add([row(t, 1)])  # Longer, still in progress.
        return replay.sample(4096, 9)

    batch = sample()
    obs = batch["obs"][..., 0, 0]
    np.testing.assert_array_equal(obs, sample()["obs"][..., 0, 0])
    starts, counts = np.unique(obs[0], return_counts=True)
    np.testing.assert_array_equal(starts, [0, 100, 101, 102, 103])
    np.testing.assert_allclose(counts / counts.sum(), [0.5] + [0.125] * 4, atol=0.03)
    first = batch["is_first"][..., 0]
    assert first[0].all()
    np.testing.assert_array_equal(first[1:], np.isin(obs[:-1], [1, 104]))
    np.testing.assert_array_equal(first[1:], obs[1:] % 100 == 0)
    assert not batch["action"][first].any() and not batch["logp"][first].any()
    np.testing.assert_array_equal(batch["terminated"][..., 0], obs == 1)
    assert not batch["truncated"].any()


def test_episode_wrap_clips_evicted_rows_and_skips_singletons():
    replay = Replay(8, 3, seed=42, sampling="episode")
    for t in range(23):
        rows = [row(t, w) for w in range(3)]
        for w, r in enumerate(rows):
            r["is_first"][0] = t == 0 or (t + w + 1) % 6 == 0
            r["truncated"][0] = (t + w + 2) % 6 == 0
        replay.add(rows)
    # Resident pairs are 21–22, 120–121 and 221–222. Rows 122 and 220 are singletons.
    batch = replay.sample(64, 7)
    obs = batch["obs"][..., 0, 0]
    assert set(obs[::2].ravel()) == {21, 120, 221}
    np.testing.assert_array_equal(obs[1::2], obs[:-1:2] + 1)
    np.testing.assert_array_equal(batch["truncated"][..., 0], np.isin(obs, [22, 121]))
    assert batch["is_first"][::2].all() and not batch["is_first"][1::2].any()


def test_images_are_copied_and_stay_uint8():
    replay = Replay(capacity=2, workers=1, seed=0)
    frame = np.full((2, 44, 44, 3), 240, np.uint8)
    replay.add([{**row(0), "obs": frame}])
    frame.fill(3)
    replay.add([{**row(1), "obs": frame}])
    obs = replay.sample(1, 2)["obs"]
    assert obs.dtype == np.uint8 and obs.flags.c_contiguous
    assert np.all(obs[0] == 240) and np.all(obs[1] == 3)
    obs.fill(0)
    assert np.all(replay.sample(1, 2)["obs"][0] == 240)


def test_invalid_batches_cannot_overwrite_existing_data():
    replay = Replay(capacity=1, workers=1, seed=1)
    with pytest.raises(ValueError):
        replay.sample(1, 1)
    replay.add([row(0)])
    with pytest.raises(ValueError):
        replay.add([row(1), row(2)])
    with pytest.raises(ValueError):
        replay.add([{**row(1), "logp": np.zeros(1, np.float32)}])
    assert np.all(replay.sample(1, 1)["obs"] == 0)
