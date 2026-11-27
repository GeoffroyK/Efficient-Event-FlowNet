"""
Plain LIF neuron (soft reset, one learned leak per channel), SpikingJelly BaseNode + Triton kernel.

    v[t] = alpha * (v[t-1] - v_threshold * s[t-1]) + (1 - alpha) * x[t],   alpha = sigmoid(leak)
    s[t] = v[t] >= v_threshold

``delayed``: the spikes of the first ``delayed`` channels leave one time step later (fixed axonal delay;
the spike of the last step is not delivered). No parameter, no extra operation on GPU.

Multi-step inputs are (T, B, C, *spatial). Every multi-step forward starts from the reset state (v = 0),
so the node needs no ``functional.reset_net``. The whole scan is one Triton kernel (forward and backward,
detach_reset=True, ATan surrogate); on CPU the same recurrence runs in torch.
"""
import torch
import torch.nn as nn
from torch import autograd
from spikingjelly.activation_based import surrogate
from spikingjelly.activation_based.neuron import BaseNode

from silif_triton.silif_triton_kernel import _HAS_TRITON, _TL_DTYPE, _shapes

try:
    import triton
    import triton.language as tl
except BaseException:  # pragma: no cover - triton optional
    triton = tl = None

_BLOCK = 256

if _HAS_TRITON:
    from silif_triton.silif_triton_kernel import _atan_surrogate

    @triton.jit
    def _lif_fwd_kernel(x_ptr, alpha_ptr, o_ptr, v_ptr, v_threshold,
                        T: tl.constexpr, N: tl.constexpr, S: tl.constexpr, C: tl.constexpr,
                        DELAYED: tl.constexpr, BLOCK: tl.constexpr, DT: tl.constexpr, SAVE_V: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        chan = (offs // S) % C
        alpha = tl.load(alpha_ptr + chan, mask=mask, other=0.0).to(tl.float32)
        v = tl.zeros([BLOCK], dtype=tl.float32)
        s = tl.zeros([BLOCK], dtype=tl.float32)
        for t in tl.static_range(0, T, 1):
            x = tl.load(x_ptr + t * N + offs, mask=mask, other=0.0).to(tl.float32)
            s_prev = s
            v = alpha * (v - v_threshold * s_prev) + (1.0 - alpha) * x
            s = (v >= v_threshold).to(tl.float32)
            o = s
            if DELAYED > 0:
                o = tl.where(chan < DELAYED, s_prev, s)
            tl.store(o_ptr + t * N + offs, o.to(DT), mask=mask)
            if SAVE_V:
                tl.store(v_ptr + t * N + offs, v, mask=mask)

    @triton.jit
    def _lif_bwd_kernel(go_ptr, x_ptr, v_ptr, alpha_ptr, gx_ptr, dalpha_ptr, v_threshold, sg_alpha,
                        T: tl.constexpr, N: tl.constexpr, S: tl.constexpr, C: tl.constexpr,
                        DELAYED: tl.constexpr, BLOCK: tl.constexpr, DT: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        chan = (offs // S) % C
        alpha = tl.load(alpha_ptr + chan, mask=mask, other=0.0).to(tl.float32)
        gv = tl.zeros([BLOCK], dtype=tl.float32)        # dL/dv[t+1] * alpha
        g_next = tl.zeros([BLOCK], dtype=tl.float32)    # dL/do[t+1]: where a delayed spike arrives
        dalpha = tl.zeros([BLOCK], dtype=tl.float32)
        for t in tl.static_range(T - 1, -1, -1):
            x = tl.load(x_ptr + t * N + offs, mask=mask, other=0.0).to(tl.float32)
            v = tl.load(v_ptr + t * N + offs, mask=mask, other=0.0)
            if t > 0:
                vp = tl.load(v_ptr + (t - 1) * N + offs, mask=mask, other=0.0)
            else:
                vp = tl.zeros([BLOCK], dtype=tl.float32)
            go = tl.load(go_ptr + t * N + offs, mask=mask, other=0.0).to(tl.float32)
            gs = go
            if DELAYED > 0:
                gs = tl.where(chan < DELAYED, g_next, go)
            g_next = go
            gv = gs * _atan_surrogate(v - v_threshold, sg_alpha) + gv
            tl.store(gx_ptr + t * N + offs, (gv * (1.0 - alpha)).to(DT), mask=mask)
            sp = (vp >= v_threshold).to(tl.float32)
            dalpha += gv * (vp - v_threshold * sp - x)
            gv = gv * alpha
        tl.store(dalpha_ptr + offs, dalpha, mask=mask)


def lif_fwd(x_seq, alpha, v_threshold, delayed, save_v=False):
    """Triton forward scan: spikes (same shape / dtype as x_seq) and, with save_v, the (T, N) fp32 membrane."""
    T, N, S, C, _ = _shapes(x_seq)
    x = x_seq.contiguous().reshape(T, N)
    o = torch.empty_like(x)
    v = torch.empty((T, N), dtype=torch.float32, device=x.device) if save_v else alpha
    _lif_fwd_kernel[(triton.cdiv(N, _BLOCK),)](
        x, alpha, o, v, float(v_threshold), T=T, N=N, S=S, C=C, DELAYED=delayed, BLOCK=_BLOCK,
        DT=_TL_DTYPE[x.dtype], SAVE_V=save_v, num_warps=4)
    return o.reshape(x_seq.shape), v


def lif_fwd_nhwc(x, alpha, T, v_threshold, delayed):
    """Forward scan of channels_last currents (T*B, C, H, W) -> spikes, same layout (inference)."""
    N, o = x.numel() // T, torch.empty_like(x)
    _lif_fwd_kernel[(triton.cdiv(N, _BLOCK),)](
        x, alpha, o, alpha, float(v_threshold), T=T, N=N, S=1, C=x.shape[1], DELAYED=delayed, BLOCK=_BLOCK,
        DT=_TL_DTYPE[x.dtype], SAVE_V=False, num_warps=4)
    return o


class LIFMultiStepTriton(autograd.Function):
    @staticmethod
    def forward(ctx, x_seq, leak, v_threshold, delayed, sg_alpha):
        alpha = torch.sigmoid(leak.float())
        need_grad = any(ctx.needs_input_grad[:2])
        x_seq = x_seq.contiguous()
        o, v = lif_fwd(x_seq, alpha, v_threshold, delayed, save_v=need_grad)
        if need_grad:
            ctx.save_for_backward(x_seq, v, alpha)
            ctx.args = (v_threshold, delayed, sg_alpha)
        return o

    @staticmethod
    def backward(ctx, go):
        x_seq, v, alpha = ctx.saved_tensors
        v_threshold, delayed, sg_alpha = ctx.args
        T, N, S, C, B = _shapes(x_seq)
        gx = torch.empty_like(x_seq)
        dalpha = torch.empty(N, dtype=torch.float32, device=x_seq.device)
        _lif_bwd_kernel[(triton.cdiv(N, _BLOCK),)](
            go.contiguous().reshape(T, N), x_seq.reshape(T, N), v, alpha, gx.reshape(T, N), dalpha,
            float(v_threshold), float(sg_alpha), T=T, N=N, S=S, C=C, DELAYED=delayed, BLOCK=_BLOCK,
            DT=_TL_DTYPE[x_seq.dtype], num_warps=4)
        gleak = dalpha.reshape(B, C, S).sum(dim=(0, 2)) * alpha * (1 - alpha)
        return gx, gleak, None, None, None


def lif_scan_torch(x_seq, alpha, v_threshold, delayed, surrogate_function=None):
    """The same scan in torch (CPU path and reference of the kernels)."""
    fire = surrogate_function or (lambda u: (u >= 0).to(u.dtype))
    alpha = alpha.view(1, -1, *[1] * (x_seq.dim() - 3)).to(x_seq.dtype)
    v = s = torch.zeros_like(x_seq[0])
    out = []
    for x in x_seq:
        v = alpha * (v - v_threshold * s.detach()) + (1 - alpha) * x
        s = fire(v - v_threshold)
        out.append(s)
    s = torch.stack(out)
    if delayed:
        d = torch.cat([torch.zeros_like(s[:1, :, :delayed]), s[:-1, :, :delayed]])
        s = torch.cat([d, s[:, :, delayed:]], dim=2)
    return s


class LIFNode(BaseNode):
    def __init__(self, channels, v_threshold=0.5, delayed=0, alpha_init=(0.05, 0.75)):
        super().__init__(v_threshold=v_threshold, v_reset=None, surrogate_function=surrogate.ATan(),
                         detach_reset=True, step_mode="m")
        self.channels, self.delayed = channels, delayed
        self.leak = nn.Parameter(torch.logit(torch.empty(channels).uniform_(*alpha_init)))

    @property
    def alpha(self):
        return torch.sigmoid(self.leak)

    def multi_step_forward(self, x_seq):
        if x_seq.is_cuda and _HAS_TRITON:
            return LIFMultiStepTriton.apply(x_seq, self.leak, self.v_threshold, self.delayed,
                                            float(self.surrogate_function.alpha))
        return lif_scan_torch(x_seq, self.alpha, self.v_threshold, self.delayed, self.surrogate_function)

    def extra_repr(self):
        return f"channels={self.channels}, v_threshold={self.v_threshold}, delayed={self.delayed}"
