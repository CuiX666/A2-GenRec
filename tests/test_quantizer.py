import unittest

import torch

from a2genrec.quantizer import ResidualPolicyQuantizer


class QuantizerTests(unittest.TestCase):
    def test_rollout_subtracts_the_selected_code_at_each_layer(self):
        model = ResidualPolicyQuantizer(code_dim=4, codebook_size=7, num_layers=3, hidden_dim=8)
        initial = torch.randn(3, 4)
        rollout = model(initial, greedy=True)
        torch.testing.assert_close(rollout.states[:, 0], initial)
        torch.testing.assert_close(rollout.states[:, 1:], rollout.states[:, :-1] - rollout.codes[:, :-1])
        torch.testing.assert_close(rollout.final_residual, initial - rollout.codes.sum(dim=1))
        for layer, actor in enumerate(model.actors):
            torch.testing.assert_close(rollout.actions[:, layer], actor(rollout.states[:, layer]).argmax(-1))
