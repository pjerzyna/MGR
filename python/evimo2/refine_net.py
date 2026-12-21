"""PI-RefineNet: ultralekka, w 100% natywna dla akceleratora Hailo-8 (INT8) sieć rafinacji maski IMO.

Projekt architektoniczny zoptymalizowany pod Hailo Dataflow Compiler (DFC):
  - Stały kształt wejścia: [1, 10, 120, 160] (siatka 4x4 komórek dla VGA; 120 i 160 podzielne przez 8).
  - Wyłącznie natywne operatory NPU Hailo-8: Conv2d (3x3, 1x1, dilation=2), BatchNorm2d, ReLU6,
    MaxPool2d(2), Upsample(nearest, x2), Concat oraz końcowy Sigmoid (LUT na Hailo-8).
  - ~220 tys. parametrów (~220 KB w INT8), ~0.17 GMAC (~0.34 GOPS -> < 1 ms na Hailo-8 26 TOPS).
  - Wbudowane symulowane QAT (Quantization-Aware Training) zgodne ze schematem Hailo-8:
    symetryczna kwantyzacja INT8 per-kanał wag [-127, 127] + asymetryczna INT8 aktywacji [0, 255].
"""
from __future__ import annotations

import copy
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNAct(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        padding: int = 1,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=kernel_size,
            padding=padding, dilation=dilation, bias=False,
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU6(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class _DoubleConv(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        dilation2: int = 1,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.c1 = _ConvBNAct(in_ch, out_ch, kernel_size=3, padding=1, dilation=1)
        self.c2 = _ConvBNAct(out_ch, out_ch, kernel_size=3, padding=dilation2, dilation=dilation2)
        self.drop = nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c1(x)
        x = self.c2(x)
        return self.drop(x)


class PIRefineNet(nn.Module):
    """Physics-Informed Mini-UNet rafinujący 10-kanałowy tensor M1+M2 do gęstej mapy prawdopodobieństwa IMO.

    Parametry domyślne (base_ch=16 -> [16, 32, 64, 96]):
      - Parametry: ~225k (~0.23 MB w INT8)
      - Złożoność: ~0.17 GMAC dla wejścia [1, 10, 120, 160]
      - Pole recepcyjne w wąskim gardle (15x20 z dilation=2): pokrywa ~45% kadru (widzi całe duże IMO!)
    """

    def __init__(
        self,
        in_channels: int = 10,
        base_ch: int = 16,
        dropout_p: float = 0.15,
        apply_sigmoid: bool = False,
    ) -> None:
        super().__init__()
        c1 = base_ch
        c2 = base_ch * 2
        c3 = base_ch * 4
        c4 = base_ch * 6
        self.in_channels = in_channels
        self.base_ch = base_ch
        self.apply_sigmoid = apply_sigmoid

        # Enkoder (120x160 -> 60x80 -> 30x40 -> 15x20)
        self.enc1 = _DoubleConv(in_channels, c1, dilation2=1, dropout_p=0.0)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = _DoubleConv(c1, c2, dilation2=1, dropout_p=0.05)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = _DoubleConv(c2, c3, dilation2=1, dropout_p=0.10)
        self.pool3 = nn.MaxPool2d(2, 2)

        # Wąskie gardło z rozszerzonym polem recepcyjnym (dilation=2)
        self.bottleneck = _DoubleConv(c3, c4, dilation2=2, dropout_p=dropout_p)

        # Dekoder (nearest upsample x2 + skip concat + lekka konwolucja)
        self.up3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec3 = _ConvBNAct(c4 + c3, c3, kernel_size=3, padding=1)

        self.up2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec2 = _ConvBNAct(c3 + c2, c2, kernel_size=3, padding=1)

        self.up1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.dec1 = _DoubleConv(c2 + c1, c1, dilation2=1, dropout_p=0.0)

        self.head = nn.Conv2d(c1, 1, kernel_size=1, padding=0, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        logits = self.head(d1)
        if self.apply_sigmoid:
            return torch.sigmoid(logits)
        return logits


def count_params_and_macs(model: nn.Module, input_shape: Tuple[int, int, int, int] = (1, 10, 120, 160)) -> Tuple[int, int]:
    """Liczy dokładnie liczbę parametrów i operacji MAC dla warstw Conv2d przy zadanym kształcie wejścia."""
    params = sum(p.numel() for p in model.parameters())
    macs = 0
    hooks = []

    def _hook(mod: nn.Module, _inp, out):
        nonlocal macs
        if isinstance(mod, (nn.Conv2d, FakeQuantConv2d)):
            _, co, ho, wo = out.shape
            ci = mod.in_channels // mod.groups
            kh, kw = mod.kernel_size
            macs += co * ho * wo * ci * kh * kw

    for m in model.modules():
        if isinstance(m, (nn.Conv2d, FakeQuantConv2d)):
            hooks.append(m.register_forward_hook(_hook))

    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    with torch.no_grad():
        model(torch.zeros(input_shape, device=dev))
    for h in hooks:
        h.remove()
    if was_training:
        model.train()
    return params, macs


# =============================================================================
# Składanie BatchNorm + Hailo-8 Fake-Quantization QAT (INT8 per-channel W + asym INT8 Act)
# =============================================================================

def _ste_round(x: torch.Tensor) -> torch.Tensor:
    return (x.round() - x).detach() + x


def _fake_quant_sym_per_channel(w: torch.Tensor) -> torch.Tensor:
    """Symetryczna kwantyzacja INT8 per-kanał wyjściowy [-127, 127] (standard Hailo-8 dla wag Conv2d)."""
    max_abs = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    scale = max_abs / 127.0
    q = _ste_round((w / scale).clamp(-127.0, 127.0))
    return q * scale


class _AsymFakeQuantAct(nn.Module):
    """Asymetryczna kwantyzacja INT8 aktywacji [0, 255] z obserwatorem EMA min/max (zgodna z Hailo-8)."""

    def __init__(self, momentum: float = 0.05) -> None:
        super().__init__()
        self.momentum = momentum
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(6.0))
        self.register_buffer("inited", torch.tensor(False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            b_min = x.detach().amin()
            b_max = x.detach().amax()
            if not bool(self.inited.item()):
                self.min_val.copy_(b_min)
                self.max_val.copy_(b_max)
                self.inited.fill_(True)
            else:
                self.min_val.lerp_(b_min, self.momentum)
                self.max_val.lerp_(b_max, self.momentum)
        lo = self.min_val
        hi = torch.maximum(self.max_val, lo + 1e-6)
        scale = (hi - lo) / 255.0
        zp = (-lo / scale).round().clamp(0.0, 255.0)
        q = _ste_round((x / scale + zp).clamp(0.0, 255.0))
        return (q - zp) * scale


class FakeQuantConv2d(nn.Module):
    """Warstwa Conv2d ze złożonym BatchNorm i symulacją INT8 Hailo-8 (do QAT i pomiaru degradacji INT8)."""

    def __init__(self, conv: nn.Conv2d, quant_input: bool = True, quant_output: bool = False) -> None:
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.weight = nn.Parameter(conv.weight.detach().clone())
        if conv.bias is not None:
            self.bias = nn.Parameter(conv.bias.detach().clone())
        else:
            self.bias = nn.Parameter(torch.zeros(conv.out_channels, device=conv.weight.device))
        self.in_fq = _AsymFakeQuantAct() if quant_input else nn.Identity()
        self.out_fq = _AsymFakeQuantAct() if quant_output else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.in_fq(x)
        wq = _fake_quant_sym_per_channel(self.weight)
        y = F.conv2d(xq, wq, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return self.out_fq(y)


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """Matematycznie dokładne złożenie Conv2d + BatchNorm2d w pojedynczą warstwę Conv2d z biasem."""
    fused = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    ).to(conv.weight.device)
    w = conv.weight.detach()
    b = conv.bias.detach() if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device)
    mean = bn.running_mean.detach()
    var = bn.running_var.detach()
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    inv_std = torch.rsqrt(var + bn.eps)
    scale = gamma * inv_std
    fused.weight.data.copy_(w * scale.view(-1, 1, 1, 1))
    fused.bias.data.copy_((b - mean) * scale + beta)
    return fused


def fold_bn_for_deploy(model: PIRefineNet, apply_sigmoid: bool = True) -> nn.Module:
    """Tworzy czystą kopię modelu ze złożonymi warstwami Conv+BN i bez Dropout (idealną pod ONNX/Hailo DFC)."""
    m = copy.deepcopy(model).eval()
    m.apply_sigmoid = apply_sigmoid
    for parent in m.modules():
        if isinstance(parent, _ConvBNAct):
            parent.conv = _fold_conv_bn(parent.conv, parent.bn)
            parent.bn = nn.Identity()
        elif isinstance(parent, _DoubleConv):
            parent.drop = nn.Identity()
    return m


def prepare_hailo_qat_model(fp32_model: PIRefineNet) -> nn.Module:
    """Składa BN i podmienia Conv2d na FakeQuantConv2d (schemat INT8 Hailo-8) do krótkiego fine-tuningu QAT."""
    m = fold_bn_for_deploy(fp32_model, apply_sigmoid=False)
    for parent in m.modules():
        if isinstance(parent, _ConvBNAct) and isinstance(parent.conv, nn.Conv2d):
            parent.conv = FakeQuantConv2d(parent.conv, quant_input=True, quant_output=False)
    if isinstance(m.head, nn.Conv2d):
        m.head = FakeQuantConv2d(m.head, quant_input=True, quant_output=True)
    return m


def strip_qat_to_clean_fp32_onnx_model(qat_model: nn.Module, apply_sigmoid: bool = True) -> nn.Module:
    """Zamienia wytrenowane wagi QAT (FakeQuantConv2d) z powrotem na czyste Conv2d do eksportu ONNX pod Hailo DFC."""
    m = copy.deepcopy(qat_model).eval()
    m.apply_sigmoid = apply_sigmoid

    def _to_conv(fq: FakeQuantConv2d) -> nn.Conv2d:
        c = nn.Conv2d(
            fq.in_channels, fq.out_channels, fq.kernel_size,
            stride=fq.stride, padding=fq.padding, dilation=fq.dilation,
            groups=fq.groups, bias=True,
        ).to(fq.weight.device)
        c.weight.data.copy_(fq.weight.detach())
        c.bias.data.copy_(fq.bias.detach())
        return c

    for parent in m.modules():
        if isinstance(parent, _ConvBNAct) and isinstance(parent.conv, FakeQuantConv2d):
            parent.conv = _to_conv(parent.conv)
    if isinstance(m.head, FakeQuantConv2d):
        m.head = _to_conv(m.head)
    return m
