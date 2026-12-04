"""CPU-only tests for the logit-comparison math used by verify_merge.py (tiny tensors)."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.training.verify_merge import compare_logits, kl_from_logits, topk_overlap


def test_identical_logits_agree_perfectly():
    g = torch.Generator().manual_seed(0)
    la = torch.randn(5, 20, generator=g)
    m = compare_logits(la, la.clone(), la.argmax(-1))
    assert m["n_positions"] == 5
    assert m["top1_agreement"] == 1.0
    assert m["top5_overlap"] == 1.0
    assert m["kl_mean"] == 0.0 and m["kl_max"] == 0.0
    assert m["max_abs_logit_diff"] == 0.0
    assert m["teacher_top1_a"] == 1.0


def test_topk_overlap_known_permutation():
    # a's top-3 ids are {0,1,2}; b's are {2,3,4}: one shared id -> 1/3
    la = torch.tensor([[9.0, 8.0, 7.0, 0.0, 0.0]])
    lb = torch.tensor([[0.0, 0.0, 9.0, 8.0, 7.0]])
    assert torch.allclose(topk_overlap(la, lb, k=3), torch.tensor([1 / 3]))
    # same set, different order -> overlap 1 even though top-1 differs
    lc = torch.tensor([[7.0, 9.0, 8.0, 0.0, 0.0]])
    assert topk_overlap(la, lc, k=3).item() == 1.0
    assert compare_logits(la, lc, torch.tensor([0]))["top1_agreement"] == 0.0


def test_kl_known_value_and_direction():
    # p_a = [0.5, 0.5], p_b = [0.9, 0.1]  ->  KL(a||b) = .5 ln(.5/.9) + .5 ln(.5/.1)
    la = torch.log(torch.tensor([[0.5, 0.5]]))
    lb = torch.log(torch.tensor([[0.9, 0.1]]))
    expected = 0.5 * torch.log(torch.tensor(0.5 / 0.9)) + 0.5 * torch.log(torch.tensor(5.0))
    assert torch.allclose(kl_from_logits(la, lb), expected.reshape(1), atol=1e-6)
    # constant shift of logits does not change the distribution
    assert kl_from_logits(la, la + 3.0).abs().max() < 1e-6
