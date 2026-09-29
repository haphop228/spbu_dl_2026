import unittest

from hw1.node import Node


class NodeTests(unittest.TestCase):
    def test_add_and_multiply(self):
        a, b, c = Node(2), Node(-3), Node(10)
        d = a + b * c
        d.backward()
        self.assertEqual(d.data, -28)
        self.assertEqual((a.grad, b.grad, c.grad, d.grad), (1, 10, -3, 1))

    def test_negative_relu_from_assignment(self):
        a, b, c = Node(2), Node(-3), Node(10)
        d = a + b * c
        e = d.relu()
        e.backward()
        self.assertEqual(e.data, 0)
        # При d = -28 ReLU постоянна в окрестности d.
        self.assertEqual((a.grad, b.grad, c.grad, d.grad, e.grad), (0, 0, 0, 0, 1))

    def test_relu(self):
        for value, expected, gradient in [(-2, 0, 0), (0, 0, 0), (2, 2, 3)]:
            with self.subTest(value=value):
                x = Node(value)
                y = 3 * x.relu()
                y.backward()
                self.assertEqual(y.data, 3 * expected)
                self.assertEqual(x.grad, gradient)

    def test_shared_subexpression(self):
        x = Node(3)
        square = x * x
        y = square * 2 + (1 + square).relu()
        y.backward()
        self.assertEqual((y.data, square.grad, x.grad), (28, 3, 18))

    def test_backward_recomputes_gradients(self):
        x = Node(-2)
        y = (x + x) * x
        for _ in range(2):
            y.backward()
            self.assertEqual(x.grad, -8)

    def test_central_difference(self):
        def f(a, b):
            return max(0, a * b + 3) * (a + b) + a * a

        h = 1e-6
        for a, b in [(1.5, -0.5), (-2.5, 2.0)]:
            with self.subTest(a=a, b=b):
                x, y = Node(a), Node(b)
                result = (x * y + 3).relu() * (x + y) + x * x
                result.backward()
                self.assertAlmostEqual(result.data, f(a, b))
                dx = (f(a + h, b) - f(a - h, b)) / (2 * h)
                dy = (f(a, b + h) - f(a, b - h)) / (2 * h)
                self.assertAlmostEqual(x.grad, dx)
                self.assertAlmostEqual(y.grad, dy)

    def test_long_chain(self):
        x = y = Node(1)
        for _ in range(2000):
            y = y + 1
        y.backward()
        self.assertEqual((y.data, x.grad), (2001, 1))

    def test_non_scalar(self):
        with self.assertRaises(TypeError):
            Node([1, 2])


if __name__ == "__main__":
    unittest.main()
