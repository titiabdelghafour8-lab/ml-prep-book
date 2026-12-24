"""The checks for forbidden functions must see the functions, and not words."""
from used import names_used


def test_other_names_for_the_same_function():
    for code in ("import torch.nn.functional as F\nF.linear(x, w)", "from torch.nn.functional import linear as f\nf(x, w)",
                 "from torch import nn\nnn.functional.linear(x, w)", "import torch\ntorch.nn.functional.linear(x, w)",
                 "import torch.nn\ntorch.nn.functional.linear(x, w)", "from torch import nn\nlayers = nn\nlayers.functional.linear(x, w)",
                 "from torch import nn\ngetattr(nn.functional, 'linear')(x, w)"):
        assert "torch.nn.functional.linear" in names_used(code), code
    assert "torch.nn.functional.*" in names_used("from torch.nn.functional import *")
    assert ".roll" in names_used("def f(x):\n    return x.roll(1)")


def test_words_are_not_functions():
    code = '"""No nn.Linear here."""\nimport torch.nn.functional as F\n# F.linear avoided\nclass LayerNorm:\n    """no conv1d"""\nLayerNorm()'
    assert names_used(code) == set()
