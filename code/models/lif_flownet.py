"""
LIFFlowNet: small, fast, fully spiking optical flow for DSEC, plain LIF neurons (neurons/lif.py).

  * input (B, T*k, H, W) voxel bins -> T steps of k bins. Each step also receives the bins of the ``in_steps - 1``
    steps before it (input delays), and is pixel-unshuffled x2: no layer runs above 1/4 of the native resolution;
  * encoder / decoder of "LIF -> conv -> BN" layers; every conv after the first receives only binary spikes. Residual and
    U-Net shortcuts add input currents (membrane shortcut), so they cost no parameter;
  * fixed one-step axonal delay on a fraction ``delay`` of the channels of every hidden layer;
  * flow = membrane of non-firing integrators: spikes are summed over the T steps, one conv per level,
    coarse-to-fine, pixel-shuffle x4 to the native 480x640.

forward(x) -> [native (B,2,2H,2W)] in eval; [native, 1/8 flow, 1/16 flow, ...] in training.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from neurons.lif import LIFNode


class ConvBN(nn.Module):
    """3x3 conv -> BN on (T*B, C, H, W); BN folds into the conv at inference."""

    def __init__(self, cin, cout, stride=1, zero_init=False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.norm = nn.BatchNorm2d(cout, momentum=0.05)
        nn.init.kaiming_normal_(self.conv.weight, nonlinearity="relu")
        if zero_init:
            nn.init.zeros_(self.norm.weight)

    def forward(self, x):
        return self.norm(self.conv(x))


class Spike(nn.Module):
    """LIF layer on (T*B, C, H, W) currents -> binary spikes, same shape."""

    def __init__(self, c, T, v_threshold, delay):
        super().__init__()
        self.T = T
        self.lif = LIFNode(c, v_threshold=v_threshold, delayed=int(c * delay))

    def forward(self, u):
        return self.lif(u.unflatten(0, (self.T, -1))).flatten(0, 1)


class Block(nn.Module):
    """Residual spiking block: u + BN(conv(LIF(u)))."""

    def __init__(self, c, T, v_threshold, delay):
        super().__init__()
        self.spike = Spike(c, T, v_threshold, delay)
        self.conv = ConvBN(c, c, zero_init=True)

    def forward(self, u):
        return u + self.conv(self.spike(u))


class LIFFlowNet(nn.Module):
    def __init__(self, T=5, bins_per_step=3, channels=(48, 64, 96, 96), enc_blocks=(0, 1, 1, 1),
                 dec_blocks=(1, 1, 1), v_threshold=0.5, delay=0.25, in_steps=5):
        super().__init__()
        self.T, self.k, self.n, L = T, bins_per_step, in_steps, len(channels)
        self.stem = None        # inference only, see fuse_stem
        self.q_in = nn.Identity()
        mk = dict(T=T, v_threshold=v_threshold)
        blocks = lambda c, n: nn.Sequential(*[Block(c, delay=delay, **mk) for _ in range(n)])  # noqa: E731
        self.down = nn.ModuleList([ConvBN(4 * bins_per_step * in_steps, channels[0])] +
                                  [ConvBN(channels[l - 1], channels[l], stride=2) for l in range(1, L)])
        self.enc = nn.ModuleList([blocks(c, n) for c, n in zip(channels, enc_blocks)])
        self.enc_spike = nn.ModuleList([Spike(c, delay=delay, **mk) for c in channels])
        self.up = nn.ModuleList([ConvBN(channels[l + 1], channels[l]) for l in range(L - 1)])
        self.dec = nn.ModuleList([blocks(channels[l], dec_blocks[l]) for l in range(L - 1)])
        self.dec_spike = nn.ModuleList([Spike(channels[l], delay=delay if l else 0.0, **mk) for l in range(L - 1)])
        self.heads = nn.ModuleList([nn.Conv2d(channels[l], 2 if l else 32, 3, padding=1) for l in range(L)])
        for h in self.heads:
            h.weight.data.mul_(0.1)
            nn.init.zeros_(h.bias)

    def fuse_stem(self):
        """Inference, BN folded: the first conv, applied to the lagged bins of each step, as one causal conv (same weights)."""
        c, b = self.down[0].conv, 4 * self.k
        C = c.out_channels
        self.stem = nn.Conv2d(self.T * b, self.T * C, 3, padding=1).to(c.weight)
        with torch.no_grad():
            self.stem.weight.zero_()
            for t in range(self.T):
                for j in range(min(t + 1, self.n)):     # bins of step t - j
                    self.stem.weight[t * C:(t + 1) * C, (t - j) * b:(t - j + 1) * b] = c.weight[:, j * b:(j + 1) * b]
            self.stem.bias.copy_(c.bias.repeat(self.T))
        self.down[0] = nn.Identity()

    def first_currents(self, x):
        B, _, H, W = x.shape
        if self.stem is not None:
            u = self.stem(F.pixel_unshuffle(x, 2)).unflatten(1, (self.T, -1)).transpose(0, 1).flatten(0, 1)
            return u.contiguous(memory_format=torch.channels_last)
        x = x.view(B, self.T, self.k, H, W).transpose(0, 1)
        if self.n > 1:
            x = F.pad(x, (0,) * 8 + (self.n - 1, 0))
            x = torch.cat([x[self.n - 1 - j:self.n - 1 - j + self.T] for j in range(self.n)], dim=2)
        return self.down[0](F.pixel_unshuffle(x.flatten(0, 1), 2))

    def integrate(self, l, s):
        """Non-firing integrators of level l: sum over the T steps, then one conv (same as integrating conv(s_t))."""
        return self.heads[l](s.unflatten(0, (self.T, -1)).sum(0))

    def forward(self, x):
        u, skips = self.first_currents(self.q_in(x)), []
        for l, (down, enc, spike) in enumerate(zip(self.down, self.enc, self.enc_spike)):
            u = enc(down(s) if l else u)
            skips.append(u)
            s = spike(u)
        flow = self.integrate(len(skips) - 1, s)
        flows = [flow]
        for l in reversed(range(len(skips) - 1)):
            u = F.interpolate(self.up[l](s), scale_factor=2, mode="nearest") + skips[l]
            s = self.dec_spike[l](self.dec[l](u))
            f = self.integrate(l, s)
            if l:
                flow = f + 2.0 * F.interpolate(flow, scale_factor=2, mode="bilinear", align_corners=False)
                flows.append(flow)
        native = F.pixel_shuffle(f, 4) + 8.0 * F.interpolate(flow, scale_factor=8, mode="bilinear", align_corners=False)
        return [native] + (flows[::-1] if self.training else [])
