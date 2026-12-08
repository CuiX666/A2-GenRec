import unittest

import torch
from torch import nn

from a2genrec.objectives import (commitment_reward, multifaceted_reward,
                                progressive_reconstruction_reward, uniformization_reward)
from a2genrec.quantizer import ResidualRollout


class RewardTests(unittest.TestCase):
    def test_commitment_reward_applies_stop_gradient_to_each_term(self):
        residual = torch.tensor([[[3.0, 1.0]]], requires_grad=True)
        codes = torch.tensor([[[1.0, 2.0]]], requires_grad=True)
        reward = commitment_reward(residual, codes, beta=0.25)
        torch.testing.assert_close(reward, torch.tensor([[-6.25]]))
        reward.sum().backward()
        torch.testing.assert_close(residual.grad, torch.tensor([[[-1.0, 0.5]]]))
        torch.testing.assert_close(codes.grad, torch.tensor([[[4.0, -2.0]]]))

    def test_uniformization_distinguishes_concentrated_and_uniform_assignments(self):
        actions = torch.tensor([[0, index] for index in range(4)])
        torch.testing.assert_close(uniformization_reward(actions, 4), torch.tensor([1.0, 4.0]))

    def test_progressive_reconstruction_decodes_sum_at_last_layer(self):
        decoder = nn.Linear(1, 1)
        with torch.no_grad():
            decoder.weight.fill_(2)
            decoder.bias.fill_(1)
        codes = torch.tensor([[[1.0], [2.0], [3.0]]])
        target = torch.tensor([[13.0]])
        reward = progressive_reconstruction_reward(codes, target, decoder)
        torch.testing.assert_close(reward, torch.tensor([[-100.0, -25.0, 0.0]]))

    def test_combined_reward_uses_the_updated_residual_and_layer_popularity(self):
        rollout = ResidualRollout(
            states=torch.tensor([[[3.0], [2.0]], [[4.0], [3.0]]]),
            actions=torch.tensor([[0, 0], [0, 1]]),
            codes=torch.tensor([[[1.0], [2.0]], [[1.0], [3.0]]]),
            log_probs=torch.zeros(2, 2), values=torch.zeros(2, 2), final_residual=torch.zeros(2, 1),
        )
        reward = multifaceted_reward(
            rollout, torch.tensor([[3.0], [5.0]]), nn.Identity(), codebook_size=2,
            beta=0.5, uniform_weight=0.2, reconstruction_weight=0.1,
        )
        torch.testing.assert_close(reward, torch.tensor([[-1.7, -5.6], [-7.4, -13.2]]).exp())
