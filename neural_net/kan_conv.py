# Research: Segmentasi Area Kebakaran Hutan dan Lahan pada Citra Satelit
# Menggunakan DeepLabV3+ dengan Backbone MobileViT untuk Wilayah Tropis Indonesia
#
# Kolmogorov-Arnold convolution (KAN convolution) for the ASPP module.
#
# Source: Lin and Deng, "Enhancing DeepLabV3+ with Kolmogorov-Arnold Convolutions
# Networks: A Multiscale Feature Extraction Approach", CVCI 2025,
# https://doi.org/10.1145/3744725.3744730. Their abstract places KAN convolutions
# with learnable B-spline activations and an adjustable grid inside the ASPP of
# DeepLabV3+ (PASCAL VOC 2012 mIoU 53.38 -> 58.41).
#
# Formulation follows the usual B-spline KAN convolution: every input channel is
# expanded into (grid_size + spline_order) B-spline basis responses, and the
# output is the sum of a base path and a spline path
#
#     y = conv_base(SiLU(x)) + conv_spline(B(x))
#
# where B(x) stacks the basis responses along the channel axis. Both paths are
# ordinary convolutions with the same kernel, dilation and padding, so a KAN
# convolution is a drop-in replacement for the 3x3 atrous convolution of an ASPP
# branch. The branch's own BatchNorm and ReLU are kept after it.

from typing import Sequence, Tuple

import torch
import torch.nn as nn


class KANConv2d(nn.Module):
    """B-spline KAN convolution with the interface of ``nn.Conv2d`` (no bias).

    Parameters
    ----------
    in_channels, out_channels : int
        Channel counts, as for ``nn.Conv2d``.
    kernel_size, padding, dilation : int
        Passed to both the base and the spline convolution.
    grid_size : int
        Number of grid intervals G on ``grid_range``. Larger G gives a finer,
        more flexible learnable activation (and more parameters).
    spline_order : int
        Order k of the B-splines (3 = cubic). Each input channel yields G + k
        basis responses.
    grid_range : tuple of float
        Interval covered by the grid. The grid is extended by k knots on both
        sides, as in the original KAN, so the basis is defined slightly beyond
        the interval; further out only the base path contributes.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        padding: int = 0,
        dilation: int = 1,
        grid_size: int = 5,
        spline_order: int = 3,
        grid_range: Tuple[float, float] = (-1.0, 1.0),
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.grid_size = int(grid_size)
        self.spline_order = int(spline_order)
        self.n_basis = self.grid_size + self.spline_order

        lo, hi = float(grid_range[0]), float(grid_range[1])
        h = (hi - lo) / self.grid_size
        knots = torch.arange(-self.spline_order, self.grid_size + self.spline_order + 1,
                             dtype=torch.float32) * h + lo
        self.register_buffer("grid", knots)  # (G + 2k + 1,)

        self.base_activation = nn.SiLU()
        self.base_conv = nn.Conv2d(in_channels, out_channels, kernel_size,
                                   padding=padding, dilation=dilation, bias=False)
        self.spline_conv = nn.Conv2d(in_channels * self.n_basis, out_channels, kernel_size,
                                     padding=padding, dilation=dilation, bias=False)
        nn.init.kaiming_uniform_(self.base_conv.weight, nonlinearity="linear")
        # Small spline weights at start, so the layer begins close to its base path.
        nn.init.normal_(self.spline_conv.weight, mean=0.0, std=0.1 / (in_channels * kernel_size))

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """Cox-de Boor recursion: (B, C, H, W) -> (B, C, H, W, G + k)."""
        g = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= g[:-1]) & (x < g[1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            left = (x - g[: -(k + 1)]) / (g[k:-1] - g[: -(k + 1)]) * bases[..., :-1]
            right = (g[k + 1:] - x) / (g[k + 1:] - g[1:-k]) * bases[..., 1:]
            bases = left + right
        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # B-splines are evaluated in float32 even under mixed precision: the
        # recursion divides by knot spacings and is not reliable in fp16.
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            b, c, hgt, wid = x.shape
            basis = self.b_splines(x)                                  # (B, C, H, W, n)
            basis = basis.permute(0, 1, 4, 2, 3).reshape(b, c * self.n_basis, hgt, wid)
            return self.base_conv(self.base_activation(x)) + self.spline_conv(basis)

    def extra_repr(self) -> str:
        return (f"{self.in_channels}, {self.out_channels}, dilation={self.base_conv.dilation}, "
                f"grid_size={self.grid_size}, spline_order={self.spline_order}")


def add_kan_aspp(
    model: nn.Module,
    grid_size: int = 5,
    spline_order: int = 3,
    grid_range: Sequence[float] = (-1.0, 1.0),
) -> nn.Module:
    """Replace the 3x3 atrous convolution of every ASPP atrous branch by a KAN
    convolution with the same channels, dilation and padding.

    The 1x1 branch, the global-pooling branch and the fusion projection are left
    unchanged. Returns the same ``model``, modified in place.
    """
    from neural_net.strip_pooling import _find_aspp

    aspp = _find_aspp(model)
    replaced = 0
    for branch in aspp.convs:
        if not isinstance(branch, nn.Sequential) or len(branch) == 0:
            continue
        conv = branch[0]
        if (isinstance(conv, nn.Conv2d) and conv.kernel_size == (3, 3)
                and conv.dilation != (1, 1) and conv.groups == 1):
            branch[0] = KANConv2d(
                conv.in_channels, conv.out_channels, kernel_size=3,
                padding=conv.padding[0], dilation=conv.dilation[0],
                grid_size=grid_size, spline_order=spline_order,
                grid_range=tuple(grid_range),
            )
            replaced += 1
    if replaced == 0:
        raise ValueError("No standard 3x3 atrous ASPP branch found "
                         "(aspp_kan cannot be combined with aspp_separable).")
    return model
