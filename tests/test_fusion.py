import unittest

import torch

from a2genrec.fusion import AttributeAnchoredClosedLoopFusion


class FusionTests(unittest.TestCase):
    def test_fusion_ignores_masked_tokens(self):
        fusion = AttributeAnchoredClosedLoopFusion(8, 4, heads=2, iterations=3).eval()
        text = torch.randn(2, 3, 8)
        visual = torch.randn(2, 3, 8)
        attributes = torch.randn(2, 8)
        mask = torch.tensor([[True, False, True], [True, True, False]])
        original = fusion(text, mask, visual, mask, attributes)
        altered = fusion(text.masked_fill(~mask.unsqueeze(-1), 50), mask, visual, mask, attributes)
        self.assertEqual(original.shape, (2, 8))
        torch.testing.assert_close(original, altered)
