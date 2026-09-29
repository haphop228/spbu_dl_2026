"""Автоматическое дифференцирование скалярных выражений в обратном режиме."""


class Node:
    """Каждое ребро хранит операнд и частную производную по нему."""

    def __init__(self, data, _edges=()):
        if getattr(data, "ndim", None) == 0:
            data = data.item()
        if not isinstance(data, (int, float)):
            raise TypeError("Ожидается вещественный скаляр")
        self.data = data
        self.grad = 0
        self._edges = _edges

    def __repr__(self):
        return f"Node(data={self.data}, grad={self.grad})"

    def __add__(self, other):
        if not isinstance(other, Node):
            other = Node(other)
        return Node(self.data + other.data, ((self, 1), (other, 1)))

    __radd__ = __add__

    def __mul__(self, other):
        if not isinstance(other, Node):
            other = Node(other)
        return Node(self.data * other.data, ((self, other.data), (other, self.data)))

    __rmul__ = __mul__

    def relu(self):
        """В точке излома выбираем производную 0."""
        return Node(max(0, self.data), ((self, int(self.data > 0)),))

    def _topological_order(self):
        """Помещаем каждый узел в список один раз, после всех его операндов."""
        order = []
        seen = set()
        stack = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                stack.extend((parent, False) for parent, _ in node._edges)
        return order

    def backward(self):
        """Заново вычисляет градиенты по всем узлам, от которых зависит результат."""
        order = self._topological_order()
        for node in order:
            node.grad = 0
        self.grad = 1
        for node in reversed(order):
            # Для x * x учитываем оба ребра, хотя сам x обходим один раз.
            for parent, derivative in node._edges:
                parent.grad += node.grad * derivative
