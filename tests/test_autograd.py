import math
from pathlib import Path

import pytest
import torch

from vitra import data_structures, utils
from vitra.energies.bond_len_constrain import BondLengthConstraintEnergy
from vitra.ForceField import ForceField
from vitra.mutate.optimizer import optimize
from vitra.sources import hashings

ROOT = Path(utils.__file__).parent


@pytest.fixture(scope="module")
def example():
    xyz, names, _ = utils.parse_pdb(str(ROOT / "exampleStructures/alanine.pdb"))
    return ForceField(), xyz, data_structures.create_info_tensors(names)


def test_checkpoint(example):
    model, _, _ = example
    weights = torch.load(ROOT / "parameters/final_model.weights", map_location="cpu")
    assert len(model.unsupported_weights) == 4
    assert all(k.startswith("electro_net.") for k in model.unsupported_weights)
    assert len(model.state_dict()) == 12
    torch.testing.assert_close(model.angleScorer.weight_sc, weights["angleScorer.weightSC"])
    torch.testing.assert_close(model.vdw.weight, weights["vdw.weight"])


@pytest.mark.parametrize("backbone", [False, True])
def test_optimizer(example, backbone):
    model, xyz, info = example
    initial, unchanged = optimize(model, xyz, info, epochs=0)
    assert torch.equal(unchanged, xyz)
    score, moved = optimize(model, xyz, info, epochs=1, backbone_rotation=backbone,
                            learning_rate=0.001)
    untouched = torch.ones(xyz.shape[1], dtype=torch.bool)
    untouched[info[2]] = False
    assert torch.equal(moved[:, untouched], xyz[:, untouched])
    torch.testing.assert_close(score, model(moved, info))
    assert score.sum() < initial.sum()
    assert all(p.grad is None for p in model.parameters())


def test_peptide_geometry():
    a, b = map(math.radians, [116.2, 121.7])
    xyz = torch.tensor([[math.cos(a), math.sin(a), 0], [0, 0, 0], [1.33, 0, 0],
                        [1.33 - math.cos(b), math.sin(b), 0]])
    description = torch.tensor([
        [0, 0, index, hashings.resi_hash[res], hashings.atom_hash[res][name], 0, 0]
        for index, res, name in [(0, "GLY", "CA"), (0, "GLY", "C"),
                                 (1, "SER", "N"), (1, "SER", "CA")]
    ])
    energy = BondLengthConstraintEnergy()
    mask = torch.ones(4, 1, dtype=torch.bool)
    assert abs(energy(description, xyz, mask).sum().item()) < 1e-5
    xyz[2:, 0] += 0.02
    assert energy(description, xyz, mask).sum().item() == pytest.approx(0.5, abs=1e-5)
    description[2:, 0] = 1
    assert energy(description, xyz, mask).sum().item() == 0


def test_total_cartesian_gradient(example):
    model, xyz, info = example
    x = xyz.clone().requires_grad_()
    gradient, = torch.autograd.grad(model(x, info).sum(), x)
    direction = gradient / gradient.norm()
    h = 0.0005
    with torch.no_grad():
        plus = model(x + h * direction, info).sum()
        minus = model(x - h * direction, info).sum()
    torch.testing.assert_close((plus - minus) / (2 * h), gradient.norm(), rtol=0.01, atol=0)


def test_periodic_density_corner():
    from vitra.energies.angle_scorer import AngleScorerEnergy

    class Density:
        @staticmethod
        def log_prob(x):
            return x[:, 0] + x[:, 1].square()

    x = torch.tensor([[math.pi, math.pi], [-math.pi, -math.pi]], requires_grad=True)
    score = AngleScorerEnergy._log_prob(Density(), x)
    torch.testing.assert_close(score[0], score[1])
    gradient, = torch.autograd.grad(score.sum(), x)
    torch.testing.assert_close(gradient[0], gradient[1])
