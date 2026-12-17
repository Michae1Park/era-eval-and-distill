import math

import pytest

from dpo import converged, preference_loss


def test_preference_loss_matches_dpo_sigmoid_loss():
    assert preference_loss(0.0) == pytest.approx(math.log(2))
    assert preference_loss(1.05) == pytest.approx(0.3, abs=0.01)
    assert preference_loss(10.0) < 1e-4
    assert preference_loss(-2.0) > preference_loss(0.0)


def test_needs_two_full_windows():
    assert not converged([0.01] * 31, window=16, stop_loss=0.3, min_gain=0.01)[0]
    assert converged([0.01] * 32, window=16, stop_loss=0.3, min_gain=0.01)[0]


def test_high_loss_keeps_training_even_if_flat():
    assert not converged([0.6] * 64, window=16, stop_loss=0.3, min_gain=0.01)[0]


def test_low_but_still_falling_keeps_training():
    losses = [0.45] * 16 + [0.25] * 16
    stop, current, previous = converged(losses, window=16, stop_loss=0.3, min_gain=0.01)
    assert not stop
    assert current == pytest.approx(0.25)
    assert previous == pytest.approx(0.45)


def test_low_and_flat_stops():
    losses = [0.6] * 16 + [0.255] * 16 + [0.25] * 16
    assert converged(losses, window=16, stop_loss=0.3, min_gain=0.01)[0]


def test_rising_low_loss_stops():
    losses = [0.2] * 16 + [0.25] * 16
    assert converged(losses, window=16, stop_loss=0.3, min_gain=0.01)[0]


def test_uses_only_the_last_two_windows():
    losses = [5.0] * 100 + [0.2] * 32
    assert converged(losses, window=16, stop_loss=0.3, min_gain=0.01)[0]


def test_teacher_fix_run_history_would_not_have_stopped_early():
    import json
    from pathlib import Path

    log = Path(__file__).resolve().parents[1] / "archive" / "runs" / "core-sft-dpo" / "train_log.json"
    if not log.exists():
        pytest.skip("archived teacher-fix DPO log not present")
    margins = [float(h["rewards/margins"]) for h in json.loads(log.read_text())["history"] if "rewards/margins" in h]
    losses = [preference_loss(m) for m in margins]
    stops = [i for i in range(32, len(losses) + 1) if converged(losses[:i], 16, 0.3, 0.01)[0]]
    assert stops, "a run whose margin reached ~2.5 should converge under the rule"
    assert stops[0] > 32
