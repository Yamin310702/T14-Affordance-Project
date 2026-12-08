"""Synthetic checks of the proposed E23 objective, not experiment results."""
import unittest

import torch

from objective import split_action_loss


class ObjectiveTests(unittest.TestCase):
    def test_direction_for_wrong_action_and_background_alarm(self):
        scores = torch.zeros(2, 19, requires_grad=True)
        total, ranking, presence = split_action_loss(scores, torch.tensor([2, 18]), torch.ones(19))
        rank_grad, = torch.autograd.grad(ranking, scores, retain_graph=True)
        self.assertLess(rank_grad[0, 2], 0)
        self.assertGreater(rank_grad[0, 3], 0)
        self.assertEqual(rank_grad[0, 18], 0)
        self.assertTrue(torch.equal(rank_grad[1], torch.zeros(19)))
        presence_grad, = torch.autograd.grad(presence, scores, retain_graph=True)
        self.assertLess(presence_grad[0, 2], 0)
        self.assertLess(presence_grad[1, 18], 0)
        self.assertGreater(presence_grad[1, 3], 0)
        self.assertTrue(torch.isfinite(total))

    def test_single_group_objects_are_finite(self):
        for labels in (torch.full((4,), 18), torch.tensor([0, 0, 1, 1])):
            scores = torch.randn(4, 19, requires_grad=True)
            total, ranking, presence = split_action_loss(scores, labels, torch.ones(19))
            self.assertTrue(torch.isfinite(total))
            if labels[0] == 18:
                self.assertEqual(ranking, 0)
            self.assertGreater(presence, 0)
            total.backward()
            self.assertTrue(torch.isfinite(scores.grad).all())


if __name__ == '__main__':
    unittest.main()
