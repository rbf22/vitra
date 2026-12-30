import math

import pytest
import torch

from vitra.energies.electro_net import ElectrostaticsData, ElectrostaticsEnergy
from vitra.sources import hashings


def pair(kind, distance):
    sites = [("LYS", "NZ", 0, 0), ("ASP", "OD1", 1, 0)]
    if kind == "stack":
        sites = [("ARG", "CZ", 0, 0), ("PHE", "RC", 0, 1)]
    if kind == "helix":
        sites = [
            ("ALA", "N", 0, 0),
            ("ASP", "OD1", 1, 0),
            ("ALA", "O", 0, 0),
            ("ALA", "N", 0, 4),
        ]
    desc = torch.tensor(
        [
            [0, chain, num, hashings.resi_hash[r], hashings.atom_hash[r][a], 0, 0]
            for r, a, chain, num in sites
        ]
    )
    coords = torch.zeros(len(sites), 3, dtype=torch.double)
    coords[1, 2] = distance
    partners = coords[:, None] + torch.eye(3, dtype=torch.double)[:2]
    pairs = [[0, 1], [1, 0]]
    if kind == "helix":
        pairs.append([2, 3])
    mask = torch.ones(len(sites), 1, dtype=torch.bool)
    return ElectrostaticsData(
        coords.requires_grad_(),
        desc,
        torch.tensor(pairs),
        torch.tensor([False, False, True][: len(pairs)]),
        mask,
        mask.double(),
        partners=partners,
    )


@pytest.mark.parametrize(
    ("kind", "key", "distance"),
    [
        ("ordinary", "weightNonVirt", 5.6),
        ("kon", "weightKon", 5.6),
        ("stack", "weightargStack", 4.19),
        ("helix", "weightotherVirtuals", 5.6),
    ],
)
def test_channel_gradient(kind, key, distance):
    model = ElectrostaticsEnergy(
        corrections=[] if kind == "ordinary" else [kind]
    ).double()

    def evaluate(d):
        data = pair(kind, d)
        main, side, atoms, network = model(data)
        assert network.numel() == 1
        torch.testing.assert_close(atoms.sum(), network.sum())
        return main.sum() + side.sum(), data.coords

    energy, xyz = evaluate(distance)
    grad, scale = torch.autograd.grad(energy, (xyz, getattr(model, key)))
    assert scale.item() < 0
    assert grad[1, 2].item() > 0
    h = 1e-5
    numeric = (evaluate(distance + h)[0] - evaluate(distance - h)[0]) / (2 * h)
    torch.testing.assert_close(grad[1, 2], numeric, atol=1e-7, rtol=1e-5)
    if kind == "ordinary":
        k = math.sqrt(200 * 0.48 * (0.02 + 0.05 / 1.4) / 298)
        expected = (
            -332 * 0.48 * math.exp(-distance * k + 0.004314 * 25) / (8.8 * distance**2)
        )
        assert energy.item() == pytest.approx(expected)


def test_exclusions():
    model = ElectrostaticsEnergy()
    data = pair("ordinary", 5)
    data.alternative_mask[0] = False
    assert model(data)[2].sum() == 0
    data.alternative_mask[:] = True
    data.atom_description[1, 0] = 1
    assert model(data)[2].sum() == 0
    data.atom_description[1, :2] = 0
    assert model(data)[2].sum() == 0
