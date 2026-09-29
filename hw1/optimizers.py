"""Оптимизаторы для плотных вещественных тензоров."""

import math

import torch


class _Optimizer(torch.optim.Optimizer):
    """Общий обход параметров. Каждый алгоритм сам вычисляет шаг в _update."""

    decoupled = False

    def __init__(self, params, **defaults):
        super().__init__(params, defaults)
        for group in self.param_groups:
            for name in ("lr", "weight_decay", "momentum"):
                if group.get(name, 0) < 0:
                    raise ValueError(f"{name} must be non-negative")
            if group.get("eps", 1) <= 0:
                raise ValueError("eps must be positive")
            if not 0 <= group.get("alpha", 0) < 1:
                raise ValueError("alpha must be in [0, 1)")
            if "betas" in group:
                b1, b2 = group["betas"]
                if not (0 <= b1 < 1 and 0 <= b2 < 1):
                    raise ValueError("betas must be in [0, 1)")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                if grad.layout != torch.strided or p.is_complex():
                    raise ValueError("Only dense real gradients are supported")

                decay = group["weight_decay"]
                if decay:
                    if self.decoupled:
                        p.mul_(1 - group["lr"] * decay)
                    else:
                        grad = grad.add(p, alpha=decay)
                self._update(p, grad, self.state[p], group)
        return loss


class Momentum(_Optimizer):
    """Вычитаем из весов накопленную с затуханием сумму градиентов с учётом lr."""

    def __init__(self, params, lr=1e-3, momentum=0.9, weight_decay=0.0):
        super().__init__(params, lr=lr, momentum=momentum, weight_decay=weight_decay)

    def _update(self, p, grad, state, group):
        if not state:
            state["velocity"] = torch.zeros_like(p)
        velocity = state["velocity"]
        velocity.mul_(group["momentum"]).add_(grad)
        p.add_(velocity, alpha=-group["lr"])


class RMSProp(_Optimizer):
    """Делим градиент на корень из скользящего среднего его квадратов."""

    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay)

    def _update(self, p, grad, state, group):
        if not state:
            state["square_avg"] = torch.zeros_like(p)
        alpha = group["alpha"]
        square_avg = state["square_avg"]
        square_avg.mul_(alpha).addcmul_(grad, grad, value=1 - alpha)
        p.addcdiv_(grad, square_avg.sqrt().add_(group["eps"]), value=-group["lr"])


class Adam(_Optimizer):
    """Оцениваем первый и второй моменты градиента и поправляем их смещение."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    def _update(self, p, grad, state, group):
        if not state:
            state["step"] = 0
            state["m"] = torch.zeros_like(p)
            state["v"] = torch.zeros_like(p)

        state["step"] += 1
        t = state["step"]
        b1, b2 = group["betas"]
        m, v = state["m"], state["v"]
        m.lerp_(grad, 1 - b1)
        v.mul_(b2).addcmul_(grad, grad, value=1 - b2)

        # Поправка к первому моменту входит в размер шага.
        step_size = group["lr"] / (1 - b1**t)
        denom = v.sqrt().div_(math.sqrt(1 - b2**t)).add_(group["eps"])
        p.addcdiv_(m, denom, value=-step_size)


class AdamW(Adam):
    """Уменьшаем веса отдельно от шага Adam, не включая штраф в моменты."""

    decoupled = True

    def __init__(
        self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    ):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
