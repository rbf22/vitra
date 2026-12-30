#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import torch

from vitra.sources import hashings, math_utils
from vitra.sources.globalVariables import EPS


class BondLengthConstraintEnergy(torch.nn.Module):
    r"""
    This module calculates a penalty for violations of ideal peptide bond geometry.
    """

    def __init__(self, name="BondLengthConstraint", dev="cpu"):
        super().__init__()
        self.name = name
        self.dev = dev
        self.float_type = torch.float
        self.weight = torch.nn.Parameter(torch.tensor([0.0], device=self.dev))
        self.mean = torch.tensor([[1.33, 121.7, 116.2]] * 20, device=self.dev)
        self.std = torch.tensor([[0.02, 3.0, 3.0]] * 20, device=self.dev)

    def _score_distribution(self, inputs, seq):
        """
        Calculates the negative log-likelihood of a given geometry.
        """
        scores = []
        for i in range(self.std.shape[1]):
            var = self.std[seq, i] ** 2
            denom = (2 * math.pi * var) ** 0.5
            num = torch.exp(-(inputs[:, i] - self.mean[seq, i]) ** 2 / (2 * var))
            norm_factor = 1.0 / denom
            log_prob = -((num / denom).clamp(min=EPS).log() - torch.log(norm_factor))
            scores.append(log_prob.unsqueeze(-1))
        return torch.cat(scores, dim=-1)

    def _peptide_indices(self, atom_description):
        """Match complete CA-C-N-CA groups within a single alternative."""
        groups = {}
        for i, (batch, chain, number, _, atom, *_) in enumerate(atom_description.tolist()):
            groups.setdefault((batch, chain, number), {})[atom] = i
        names = {atoms[key]: key for atoms in hashings.atom_hash.values()
                 for key in ("CA", "C", "N") if key in atoms}
        residues = {key: {names[a]: idx for a, idx in atoms.items() if a in names}
                    for key, atoms in groups.items()}
        rows = []
        for (batch, chain, number), left in residues.items():
            right = residues.get((batch, chain, number + 1), {})
            if "CA" in left and "C" in left and "N" in right and "CA" in right:
                rows.append((left["C"], right["N"], left["CA"], right["CA"]))
        return torch.tensor(rows, device=self.dev, dtype=torch.long).reshape(-1, 4)

    def _calculate_geometry_and_scores(self, scored_bonds, ca_indices_c, ca_indices_n, coords, resname):
        """Calculates bond lengths, angles, and scores."""
        if scored_bonds is None or ca_indices_c is None or ca_indices_n is None:
            return None, None

        try:
            c_coords = coords[scored_bonds[:, 0]]
            n_coords = coords[scored_bonds[:, 1]]
            ca_c_coords = coords[ca_indices_c]
            ca_n_coords = coords[ca_indices_n]
        except (TypeError, IndexError):
            return None, None

        v_cn = n_coords - c_coords
        v_nca_n = ca_n_coords - n_coords
        v_cac_c = c_coords - ca_c_coords

        c_n_ca_angle, mask1, _ = math_utils.angle2dVectors(-v_cn, v_nca_n)
        ca_c_n_angle, mask2, _ = math_utils.angle2dVectors(v_cac_c, -v_cn)
        valid_angles = mask1.squeeze(-1) & mask2.squeeze(-1)

        peptide_bond_length = torch.norm(v_cn, dim=1)
        distro_input = torch.cat([peptide_bond_length[valid_angles].unsqueeze(-1),
                                  torch.rad2deg(c_n_ca_angle[valid_angles]),
                                  torch.rad2deg(ca_c_n_angle[valid_angles])], dim=1)

        if distro_input.shape[0] > 0:
            seq = resname[scored_bonds[valid_angles][:, 0]].long()
            scores = self._score_distribution(distro_input, seq).sum(-1)
            return scores, scored_bonds[valid_angles]
        return None, None

    def forward(self, atom_description, coords, alternatives):
        """
        Forward pass for the BondLengthConstraintEnergy module.
        """
        batch_ind = atom_description[:, hashings.atom_description_hash['batch']].long()
        resnum = atom_description[:, hashings.atom_description_hash['resnum']].long()
        chain_ind = atom_description[:, hashings.atom_description_hash['chain']].long()
        resname = atom_description[:, hashings.atom_description_hash['resname']]

        batch_size = batch_ind.max() + 1 if len(batch_ind) > 0 else 1
        n_res = torch.max(resnum) + 1 if len(resnum) > 0 else 1
        n_chains = chain_ind.max() + 1 if len(chain_ind) > 0 else 1
        resi_energy = torch.zeros((batch_size, n_chains, n_res, alternatives.shape[-1]),
                                  dtype=self.float_type, device=self.dev)

        for alt, present in enumerate(alternatives.bool().T):
            indices = torch.where(present)[0]
            groups = indices[self._peptide_indices(atom_description[present])]
            if not len(groups):
                continue
            scores, bonds = self._calculate_geometry_and_scores(
                groups[:, :2], groups[:, 2], groups[:, 3], coords, resname)
            if scores is not None:
                carbon = bonds[:, 0]
                resi_energy[batch_ind[carbon], chain_ind[carbon], resnum[carbon], alt] = (
                    scores * (1 + torch.tanh(self.weight)))
        return resi_energy

    def get_weights(self):
        """Returns the weights of the module."""
        return self.weight

    def get_num_params(self):
        """Returns the number of parameters in the module."""
        return sum(p.numel() for p in self.parameters())
