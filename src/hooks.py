from collections.abc import Callable
from typing import Optional

import torch
import torch.nn as nn


HookHandler = Callable[[torch.Tensor, "HookPoint"], Optional[torch.Tensor]]


class HookPoint(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.handlers: list[HookHandler] = []
        self.intervention: Optional[nn.Module] = None

    def add_handler(self, handler: HookHandler):
        self.handlers.append(handler)

    def clear_handlers(self):
        self.handlers.clear()

    def set_intervention(self, intervention: Optional[nn.Module]):
        self.intervention = intervention

    def clear_intervention(self):
        self.intervention = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for handler in self.handlers:
            updated = handler(x, self)
            if updated is not None:
                x = updated

        if self.intervention is not None:
            x = self.intervention(x)

        return x
