from typing import Optional

import torch

from src.hooks import HookPoint


class ActivationTrace:
    def __init__(self, clone: bool = True, detach: bool = True, move_to_cpu: bool = False):
        self.clone = clone
        self.detach = detach
        self.move_to_cpu = move_to_cpu
        self.activations: dict[str, torch.Tensor] = {}
        self.hook_points: list[HookPoint] = []

    def record(self, tensor: torch.Tensor, hook_point: HookPoint):
        value = tensor
        if self.detach:
            value = value.detach()
        if self.clone:
            value = value.clone()
        if self.move_to_cpu:
            value = value.cpu()
        self.activations[hook_point.name] = value
        return tensor

    def attach(self, model, names: Optional[set[str]] = None):
        self.clear()
        for module in model.modules():
            if isinstance(module, HookPoint) and (names is None or module.name in names):
                module.add_handler(self.record)
                self.hook_points.append(module)
        return self

    def remove(self):
        for hook_point in self.hook_points:
            hook_point.handlers = [handler for handler in hook_point.handlers if handler is not self.record]
        self.hook_points.clear()

    def clear(self):
        self.activations.clear()
        self.remove()

    def get(self, name: str) -> torch.Tensor:
        return self.activations[name]
