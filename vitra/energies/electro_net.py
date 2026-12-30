from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from vitra import data_structures
from vitra.sources import hashings
from vitra.sources.globalVariables import PADDING_INDEX, TEMPERATURE

DIELECTRIC = 8.8
IONIC_STRENGTH = 0.05


@dataclass
class ElectrostaticsData:
    """Data class for electrostatics energy calculation."""

    coords: torch.Tensor
    atom_description: torch.Tensor
    atom_pairs: torch.Tensor
    hbond_net: torch.Tensor
    alternative_mask: torch.Tensor
    facc: torch.Tensor
    calculate_helical_dipoles: bool = False
    partners: torch.Tensor | None = None


class ElectrostaticsEnergy(torch.nn.Module):
    def __init__(
        self, name="Electrostatics", dev="cpu", backbone_atoms=None, corrections=()
    ):
        super().__init__()
        self.name = name
        self.dev = dev
        self.backbone_atoms = backbone_atoms if backbone_atoms is not None else []
        self.float_type = torch.float
        self.weight = torch.nn.Parameter(
            torch.tensor([0], dtype=self.float_type, device=self.dev)
        )
        self.corrections = frozenset(corrections)
        if self.corrections - {"kon", "stack", "helix"}:
            raise ValueError("Unknown electrostatic correction")
        for key in (
            "weightNonVirt",
            "weightargStack",
            "weightotherVirtuals",
            "weightKon",
        ):
            self.register_parameter(key, torch.nn.Parameter(torch.zeros(1, device=dev)))
        self.constant = math.exp(-0.004314 * (TEMPERATURE - 273))

    def _get_base_tensors(self, atom_description, atom_pairs):
        """Gets the base tensors for the calculation."""
        at_name1 = atom_description[
            (atom_pairs[:, 0], hashings.atom_description_hash["at_name"])
        ].long()
        at_name2 = atom_description[
            (atom_pairs[:, 1], hashings.atom_description_hash["at_name"])
        ].long()
        return at_name1, at_name2

    def _get_masks(self, at_name1, at_name2, ncp_mask, ccp_mask):
        """Gets the masks for the calculation."""
        rc_mask1 = (at_name1 == hashings.atom_hash["PHE"]["RC"]) | (
            at_name1 == hashings.atom_hash["TYR"]["RC"]
        )
        rc_mask2 = (at_name2 == hashings.atom_hash["PHE"]["RC"]) | (
            at_name2 == hashings.atom_hash["TYR"]["RC"]
        )
        arg_involved = (at_name1 == hashings.atom_hash["ARG"]["CZ"]) & (
            (at_name2 == hashings.atom_hash["ARG"]["CZ"]) | rc_mask2
        ) | (at_name2 == hashings.atom_hash["ARG"]["CZ"]) & (
            (at_name1 == hashings.atom_hash["ARG"]["CZ"]) | rc_mask1
        )
        is_charged_mask = (
            hashings.atom_Properties[
                (at_name1, hashings.property_hashings["hbond_params"]["charged"])
            ].eq(1)
            | ncp_mask[:, 0]
            | ccp_mask[:, 0]
        ) & (
            hashings.atom_Properties[
                (at_name2, hashings.property_hashings["hbond_params"]["charged"])
            ].eq(1)
            | ncp_mask[:, 1]
            | ccp_mask[:, 1]
        ) | arg_involved
        return is_charged_mask, arg_involved

    def _stack(self, data, pairs, distance, names):
        if data.partners is None:
            raise ValueError("Stacking requires two plane partners per site")
        anchors = data.partners[pairs]
        vectors = anchors - data.coords[pairs].unsqueeze(2)
        normals = torch.linalg.cross(vectors[:, :, 0], vectors[:, :, 1])
        valid = (anchors != PADDING_INDEX).all(dim=(1, 2, 3)) & (
            normals.norm(dim=-1) > 1e-7
        ).all(1)
        a, b = normals.unbind(1)
        sine = torch.linalg.cross(a, b).norm(dim=-1)
        cosine = (a * b).sum(-1).abs()
        theta = torch.atan2(sine, torch.where(valid, cosine, 1.0))
        valid = valid & (theta <= math.pi / 6) & (distance >= 3.9) & (distance <= 4.3)
        both = (names == hashings.atom_hash["ARG"]["CZ"]).all(1)
        q = torch.where(both, -1.0, -0.5)
        effective = 3 + (distance - 4.1).abs()
        angle_factor = (theta / math.radians(10)).clamp_min(1)
        energy = self._screen(q, effective) / (
            distance * effective.square() * angle_factor
        )
        return torch.where(valid, energy, 0.0)

    def _screen(self, product, distance):
        ionic = 0.02 + IONIC_STRENGTH / 1.4
        k = (200 * product.abs() * ionic / TEMPERATURE).sqrt()
        return 332 * product * torch.exp(-distance * k) / (DIELECTRIC * self.constant)

    def net(self, data: ElectrostaticsData):
        """Score each unordered pair once. Helix detection needs directed H bonds."""
        desc = data.atom_description
        raw = data.atom_pairs.long()
        if (data.calculate_helical_dipoles or "helix" in self.corrections) and desc[
            :, 2
        ].max() >= 3:
            if data.alternative_mask.shape[1] != 1:
                raise ValueError("Helix inference requires one conformer")
            ncp, ccp = data_structures.get_helical_dipoles(
                raw, data.hbond_net, desc, data.alternative_mask
            )
        else:
            ncp = ccp = torch.zeros_like(raw, dtype=torch.bool)
        first, second = self._get_base_tensors(desc, raw)
        charged, stack = self._get_masks(first, second, ncp, ccp)
        i, j = raw.T
        keep = (
            charged & (desc[i, 0] == desc[j, 0]) & (desc[i, 1:3] != desc[j, 1:3]).any(1)
        )
        # The force field supplies both orientations. Also accept single reversed pairs.
        ordered, order = raw[keep].sort(dim=1)
        pairs, inverse = torch.unique(ordered, dim=0, return_inverse=True)
        selected = inverse.new_empty(len(pairs))
        selected.scatter_(0, inverse, torch.arange(len(inverse), device=inverse.device))
        n = ncp[keep].gather(1, order)[selected]
        c = ccp[keep].gather(1, order)[selected]
        i, j = pairs.T
        distance = (data.coords[i] - data.coords[j]).norm(dim=1)
        names = desc[pairs, hashings.atom_description_hash["at_name"]].long()
        props = hashings.atom_Properties.to(names.device)[names]
        keys = hashings.property_hashings
        hb = keys["hbond_params"]
        q = props[..., hb["charge"]].to(distance)
        virtual = props[..., keys["other_params"]["virtual"]] == 1
        dipole = n | c
        q = torch.where(n, 0.5, torch.where(c, -0.5, q))
        product = q.prod(1)
        usable = (q != PADDING_INDEX).all(1) & (product != 0)
        real = usable & ~(virtual | dipole).any(1)
        radius = props[..., keys["solvenergy_props"]["radius"]].sum(1) - 0.09
        d = torch.maximum(distance, radius).clamp_min(1e-6)
        r = torch.where(product < 0, d.clamp_min(3.5), d)
        base = self._screen(product, r) / r.square()
        energy = torch.where(real, base, 0.0) * (1 + self.weightNonVirt.tanh())
        if "kon" in self.corrections:
            inter = (
                real
                & (desc[i, 1] != desc[j, 1])
                & (props[..., hb["dipole"]] == 0).all(1)
            )
            approach = (d + d.square() / 30).clamp_min(6)
            k = (200 * product.abs() * IONIC_STRENGTH / TEMPERATURE).sqrt()
            kon = (
                166
                * product
                * torch.exp(-k * (approach - 6))
                / (88 * approach * self.constant * (1 + 6 * k))
            )
            energy = energy + torch.where(inter, kon, 0.0) * (1 + self.weightKon.tanh())
        if dipole.any():
            r = distance.clamp_min(2.8)
            denominator = torch.where(dipole.all(1), r.square(), r.clamp_min(4))
            helix = self._screen(product, r) / (r * denominator)
            energy = energy + torch.where(usable & dipole.any(1), helix, 0.0) * (
                1 + self.weightotherVirtuals.tanh()
            )
        if "stack" in self.corrections:
            mask = stack[keep][selected]
            extra = self._stack(
                data, pairs[mask], distance[mask].clamp_min(1e-6), names[mask]
            )
            energy = energy.index_add(
                0, torch.where(mask)[0], extra * (1 + self.weightargStack.tanh())
            )
        within = distance <= 15
        return energy[within], pairs[within]

    def forward(self, data: ElectrostaticsData):
        """Forward pass for the ElectrostaticsEnergy module."""
        network_energy, network_pairs = self.net(data)
        atom_energy = self.bind_to_atoms(
            network_energy, network_pairs, data.alternative_mask
        )

        is_backbone_mask = torch.zeros(
            data.atom_description.shape[0], dtype=torch.bool, device=self.dev
        )
        for bb_atom in self.backbone_atoms:
            is_backbone_mask |= data.atom_description[
                :, hashings.atom_description_hash["at_name"]
            ].eq(bb_atom)

        residue_energy_mc, residue_energy_sc = self.bind_to_resi(
            atom_energy * data.facc.clamp_min(0.3) * (1 + self.weight.tanh()),
            data.atom_description,
            is_backbone_mask,
        )
        return (
            residue_energy_mc.unsqueeze(-1),
            residue_energy_sc.unsqueeze(-1),
            atom_energy,
            network_energy,
        )

    def bind_to_resi(self, atomEnergy, atom_description, is_backbone_mask):
        """Binds the electrostatic energy to residues."""
        batch = (
            torch.max(atom_description[:, hashings.atom_description_hash["batch"]]) + 1
        )
        nres = (
            torch.max(atom_description[:, hashings.atom_description_hash["resnum"]]) + 1
        )
        naltern = atomEnergy.shape[-1]
        nchains = (
            torch.max(atom_description[:, hashings.atom_description_hash["chain"]]) + 1
        )
        resIndex = (
            atom_description[:, hashings.atom_description_hash["resnum"]]
            .long()
            .unsqueeze(-1)
            .expand(atom_description.shape[0], naltern)
        )
        chaIndex = (
            atom_description[:, hashings.atom_description_hash["chain"]]
            .long()
            .unsqueeze(-1)
            .expand(atom_description.shape[0], naltern)
        )
        alt_index = (
            torch.arange(0, naltern, dtype=torch.long, device=self.dev)
            .unsqueeze(0)
            .expand(atom_description.shape[0], naltern)
        )
        batchIndex = (
            atom_description[:, hashings.atom_description_hash["batch"]]
            .long()
            .unsqueeze(-1)
            .expand(atom_description.shape[0], naltern)
        )
        mask_padding = ~resIndex.eq(PADDING_INDEX)
        is_backbone_mask = is_backbone_mask.unsqueeze(-1).expand(-1, naltern)
        finalMC = torch.zeros(
            (batch, nchains, nres, naltern), dtype=atomEnergy.dtype, device=self.dev
        )
        finalSC = torch.zeros(
            (batch, nchains, nres, naltern), dtype=atomEnergy.dtype, device=self.dev
        )
        mask = is_backbone_mask & mask_padding
        indices = (
            batchIndex[mask],
            chaIndex.long()[mask],
            resIndex.long()[mask],
            alt_index[mask],
        )
        finalMC.index_put_(indices, (atomEnergy[mask]), accumulate=True)
        mask = mask_padding & ~is_backbone_mask
        indices = (
            batchIndex[mask],
            chaIndex[mask],
            resIndex[mask].long(),
            alt_index[mask],
        )
        finalSC.index_put_(indices, (atomEnergy[mask]), accumulate=True)
        return finalMC, finalSC

    def bind_to_atoms(self, energy, pairs, altern_mask):
        i, j = pairs.T
        share = energy[:, None] * 0.5 * (altern_mask[i] & altern_mask[j])
        return (
            energy.new_zeros(altern_mask.shape)
            .index_add(0, i, share)
            .index_add(0, j, share)
        )
