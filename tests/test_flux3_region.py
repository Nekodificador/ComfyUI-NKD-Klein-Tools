"""Klein 3 regions: each run uses its own mask.  python tests/test_flux3_region.py"""
import importlib
import sys
from pathlib import Path

import torch

PACK = Path(__file__).resolve().parents[1]
for p in (PACK.parents[1], PACK.parent):
    sys.path.insert(0, str(p))
flux3 = importlib.import_module(f"{PACK.name}.flux3_attn")


def _mask(vecs):
    """One model call with a region rule per vector, all on the same reference."""
    rules = [{"ref": 0, "region_vec": v, "in_bias": 0.0, "out_bias": -5.0} for v in vecs]
    layout = {"canvas": 4, "refs": [2]}
    x = torch.zeros(1, 6, 8)
    first = flux3.apply_rules(x, x, x, None, rules, layout, {})[2]
    again = flux3.apply_rules(x, x, x, None, rules, layout, {})[2]   # the next block of the same call
    assert torch.equal(first, again)
    return first[0, 0, :4, 4]


def test_runs_do_not_share_masks():
    for i in range(200):
        v = torch.full((4,), i / 200)   # a different mask every run
        assert torch.allclose(_mask([v]), -5.0 * (1 - v)), i


def test_rules_of_one_call_add_up():
    a, b = torch.tensor([1.0, 0, 0, 0]), torch.tensor([0, 0, 0, 1.0])
    assert torch.equal(_mask([a, b]), -5.0 * (1 - a) - 5.0 * (1 - b))


if __name__ == "__main__":
    test_runs_do_not_share_masks()
    test_rules_of_one_call_add_up()
    print("ok")
