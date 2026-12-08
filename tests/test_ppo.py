import unittest

import torch

from a2genrec.objectives import clipped_actor_loss, critic_loss, discounted_advantages


class PPOTests(unittest.TestCase):
    def test_advantages_clip_and_critic_targets(self):
        rewards = torch.tensor([[2.0, 4.0]])
        values = torch.tensor([[1.0, 2.0]], requires_grad=True)
        advantages = discounted_advantages(rewards, values, gamma=0.5)
        torch.testing.assert_close(advantages, torch.tensor([[3.0, 2.0]]))
        loss = clipped_actor_loss(torch.tensor([[2.0, 2.0]]).log(), torch.zeros((1, 2)), advantages, 0.2)
        torch.testing.assert_close(loss, torch.tensor(-6.0))
        torch.testing.assert_close(critic_loss(values, rewards), torch.tensor(14.5))
