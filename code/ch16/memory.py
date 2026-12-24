"""Remember the first letter: a task that needs a long memory, and the gradient on its way back through time."""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from sequences import CausalConv


# [snip:first]
def first_letter(count: int, places: int,
                 draw: torch.Generator) -> tuple[Tensor, Tensor]:
    """Rows of random letters 1 to 8. The answer is the first one, asked at the end."""
    x = torch.randint(1, 9, (count, places), generator=draw, device=draw.device)
    return x, x[:, 0].clone()
# [/snip]


# [snip:back]
def way_back(net: nn.Module, inputs: Tensor) -> list[float]:
    """Size of the gradient of the last state with respect to the input at each place."""
    inputs = inputs.clone().requires_grad_()
    states, _ = net(inputs)
    weights = torch.randn_like(states[:, -1])
    gradient, = torch.autograd.grad((states[:, -1] * weights).sum(), inputs)
    return gradient.square().mean(dim=(0, 2)).sqrt().tolist()
# [/snip]


# [snip:start]
@torch.no_grad()
def better_start(net: nn.Module) -> None:
    """Both changes make the state change little from place to place."""
    if isinstance(net, nn.GRU):
        width = net.hidden_size
        net.bias_ih_l0[width:2 * width] = 4.0    # the gate z begins at sigmoid(4) = 0.98
    else:
        nn.init.orthogonal_(net.weight_hh_l0)    # keeps every length (Section 2.6)
# [/snip]


class Reader(nn.Module):
    """Reads a row and gives the scores of the 8 letters from the last state. kind: "tanh", "gru" or "tree"."""

    def __init__(self, kind: str, start: str = "usual", width: int = 128, places: int = 5) -> None:
        super().__init__()
        self.kind = kind
        self.look = nn.Embedding(9, 32 if kind != "tree" else width)
        if kind == "tree":
            gaps = [2**i for i in range(math.ceil(math.log2(places)))]
            self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in gaps)
            self.convs = nn.ModuleList(CausalConv(width, width, 2, gap) for gap in gaps)
            if start == "better":
                for conv in self.convs:         # the start for ReLU from Section 14.3
                    nn.init.kaiming_normal_(conv.layer.weight, nonlinearity="relu")
        else:
            self.net = (nn.GRU if kind == "gru" else nn.RNN)(32, width, batch_first=True)
            if start == "better":
                better_start(self.net)
        self.last = nn.Linear(width, 8)

    def forward(self, x: Tensor) -> Tensor:
        h = self.look(x)
        if self.kind == "tree":
            for norm, conv in zip(self.norms, self.convs):
                h = h + torch.relu(conv(norm(h)))
        else:
            h = self.net(h)[0]
        return self.last(h[:, -1])


def share_right(kind: str, places: int, start: str = "usual", seed: int = 0, steps: int = 2000, rate: float = 1e-3, device: str = "cpu") -> float:
    """Train on fresh rows, then the share of right answers on 2,000 new ones. Guessing gives 0.125."""
    torch.manual_seed(seed)
    draw = torch.Generator(device=device).manual_seed(seed)
    model = Reader(kind, start, places=places).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    for _ in range(steps):
        x, answer = first_letter(128, places, draw)
        loss = F.cross_entropy(model(x), answer - 1)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    x, answer = first_letter(2000, places, draw)
    with torch.no_grad():
        return (model(x).argmax(1) == answer - 1).float().mean().item()
