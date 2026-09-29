import unittest

import torch
from torch import nn

from hw1.fashion import (
    ACTIVATIONS,
    INITIALIZATIONS,
    BaseNetwork,
    diagnostics,
    histograms,
    initialize,
    train_epoch,
    weights,
)


class FashionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.x = torch.randn(7, 2, 2)
        self.y = torch.tensor([0, 1, 0, 0, 0, 1, 1])

    def test_base_network_and_diagnostics(self):
        for activation, fn in ACTIVATIONS.items():
            for init in INITIALIZATIONS:
                with self.subTest(activation=activation, init=init):
                    model = BaseNetwork(fn, 4, 2, (8, 4))
                    initialize(model, activation, init)
                    self.assertEqual(model(self.x).shape, (7, 2))
                    before = weights(model)
                    stats = list(diagnostics(model, self.x, self.y))
                    self.assertEqual(
                        [s["layer"] for s in stats], ["L1", "A1", "L2", "A2", "L3"]
                    )
                    self.assertTrue(all(p.grad is None for p in model.parameters()))
                    torch.testing.assert_close(weights(model), before)
                    if activation == "Identity":
                        for key in ("output_rms", "grad_rms"):
                            self.assertEqual(stats[0][key], stats[1][key])

    def test_gradient_of_logits(self):
        model = BaseNetwork(nn.ReLU(), 4, 2, (8,))
        stats = list(diagnostics(model, self.x, self.y))
        # Производная средней кросс-энтропии по логитам равна (p - y) / n.
        p = model(self.x).detach().softmax(dim=1)
        expected = (p - nn.functional.one_hot(self.y, 2)) / len(self.y)
        self.assertAlmostEqual(
            stats[-1]["grad_rms"], expected.square().mean().sqrt().item()
        )

    def test_weight_counts_exclude_biases(self):
        model = BaseNetwork(nn.Tanh(), 4, 2, (8,))
        w = weights(model)
        rows = list(histograms({("SGD", 42, 0): w}))
        self.assertEqual(sum(r["count"] for r in rows), 4 * 8 + 8 * 2)

    def test_grad_norm_is_measured_before_update(self):
        model = BaseNetwork(nn.Tanh(), 4, 2, (8,))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        loss = nn.functional.cross_entropy(model(self.x), self.y)
        loss.backward()
        expected = torch.cat([p.grad.flatten() for p in model.parameters()]).norm()
        measured_loss, norm = train_epoch(
            model, optimizer, (self.x, self.y), 7, torch.Generator().manual_seed(7)
        )
        self.assertAlmostEqual(measured_loss, loss.item(), places=6)
        self.assertAlmostEqual(norm, expected.item(), places=6)
