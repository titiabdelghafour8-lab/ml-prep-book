"""Stream challenge: 2-D convolution without Python loops. 20 minutes, no AI, no notes.

As in deep learning, the kernel is not flipped, and there is no padding.
"""


def conv2d(x, kernels, stride=1):
    """x: (N, C, H, W), kernels: (K, C, h, w). Return (N, K, H', W').

    H' = (H - h) // stride + 1, and the same for W'.
    """
    raise NotImplementedError
