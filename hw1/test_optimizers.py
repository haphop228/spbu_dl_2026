import unittest

import torch

from hw1.optimizers import Adam, AdamW, Momentum, RMSProp

CASES = (
    (Momentum, torch.optim.SGD, {"momentum": 0.8}),
    (RMSProp, torch.optim.RMSprop, {"alpha": 0.93, "eps": 1e-6}),
    (Adam, torch.optim.Adam, {"betas": (0.8, 0.95), "eps": 1e-6}),
    (AdamW, torch.optim.AdamW, {"betas": (0.8, 0.95), "eps": 1e-6}),
)


class OptimizerTests(unittest.TestCase):
    def test_steps_match_torch(self):
        # У второго параметра свой lr и первый градиент появляется позже.
        def make_case(cls, options):
            x = torch.tensor([1.0, -0.5], dtype=torch.float64, requires_grad=True)
            y = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
            groups = [{"params": [x]}, {"params": [y], "lr": 0.1}]
            return x, y, cls(groups, lr=0.03, weight_decay=0.05, **options)

        steps = (
            ([0.1, -0.7], None),
            ([0.0, 0.0], 0.3),
            (None, -0.5),
            ([-0.2, 0.9], 0.0),
        )
        for cls, reference, options in CASES:
            with self.subTest(optimizer=cls.__name__):
                ours = make_case(cls, options)
                expected = make_case(reference, options)
                for dx, dy in steps:
                    for x, y, optimizer in (ours, expected):
                        x.grad = None if dx is None else x.new_tensor(dx)
                        y.grad = None if dy is None else y.new_tensor(dy)
                        optimizer.step()
                        if dx is not None:
                            torch.testing.assert_close(x.grad, x.new_tensor(dx))
                    for p, q in zip(ours[:2], expected[:2]):
                        torch.testing.assert_close(p, q, rtol=1e-12, atol=1e-12)

    def test_missing_gradient_skips_decay_and_state(self):
        for cls, _, _ in CASES:
            with self.subTest(optimizer=cls.__name__):
                p = torch.tensor(2.0, requires_grad=True)
                optimizer = cls([p], lr=0.1, weight_decay=0.2)
                optimizer.step()
                self.assertEqual(p.item(), 2.0)
                self.assertNotIn(p, optimizer.state)

    def test_adamw_zero_gradient_only_decays_weight(self):
        p = torch.tensor(2.0, requires_grad=True)
        p.grad = torch.zeros_like(p)
        AdamW([p], lr=0.1, weight_decay=0.2).step()
        self.assertAlmostEqual(p.item(), 2.0 * (1 - 0.1 * 0.2))

    def test_closure_and_convergence(self):
        for cls, _, _ in CASES:
            with self.subTest(optimizer=cls.__name__):
                p = torch.tensor(2.0, requires_grad=True)
                optimizer = cls([p], lr=0.1, weight_decay=0.0)

                def closure(p=p, optimizer=optimizer):
                    optimizer.zero_grad()
                    loss = (p - 1).square()
                    loss.backward()
                    return loss

                self.assertEqual(optimizer.step(closure).item(), 1.0)
                for _ in range(99):
                    optimizer.step(closure)
                self.assertAlmostEqual(p.item(), 1.0, delta=0.02)

    def test_invalid_options(self):
        for cls, options in (
            (Momentum, {"momentum": -1}),
            (RMSProp, {"alpha": 1.1}),
            (Adam, {"betas": (0.9, 1.0)}),
            (AdamW, {"lr": -0.1}),
            (AdamW, {"weight_decay": -0.01}),
        ):
            with (
                self.subTest(optimizer=cls.__name__, options=options),
                self.assertRaises(ValueError),
            ):
                cls([torch.tensor(1.0)], **options)


if __name__ == "__main__":
    unittest.main()
