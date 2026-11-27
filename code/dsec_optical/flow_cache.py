"""
Voxel-grid cache + dataset for DSEC optical flow (fast SpikeFlowNet pipeline).

The on-the-fly loader (``loader_dsec.Sequence``) re-reads ~2M events per sample
from the compressed events.h5 and voxelises them at 480x640 on the CPU every
epoch (~0.2-0.6 s/sample, the bottleneck of ``train_dsec_flow.py``). This module
does it once. Per recording it writes

    <cache_root>/<seq>/voxel<BINS>_<H>x<W>.npy   (N, BINS, H, W) float16
    <cache_root>/<seq>/valid.npy                  (N,) bool   (False: no events)

for every flow-GT file j: events in [from_ts_j, to_ts_j), the same normalised
``VoxelGrid`` as the on-the-fly loader, then AvgPool to H x W (= the old
``downsample_ratio`` transform). GT flow is read from the original 16-bit PNGs
at train time (native 480x640, exact).

``--rep hist``: event histograms instead, ``hist<BINS>_<H>x<W>.npy`` (N, 2*BINS, H, W) float16: for each of
BINS equal time bins of [from_ts_j, to_ts_j), the number of ON then OFF events of each pixel (rectified
position rounded), summed over the downsample x downsample blocks. Raw counts, no normalisation.

Build (CPU only, ~10 min):
    python -m dsec_optical.flow_cache --bins 15 --downsample 2 --workers 18
    python -m dsec_optical.flow_cache --rep hist --bins 5 --downsample 2 --workers 18
"""
import argparse
import os
import random
from multiprocessing import Pool
from pathlib import Path
import sys
from typing import List

import numpy as np
import torch  # before cv2/hdf5plugin: loads the env's libstdc++ (the node's /lib64 one is too old)
import torch.nn.functional as F
_sys_path = list(sys.path)
try:
    import cv2
except ImportError:  # nodes without libGL (e.g. the H200 node): imageio FreeImage reads the same 16-bit PNG
    # cv2's bootstrap already put its package dir on sys.path (shadows stdlib `typing` in the
    # torch.compile worker subprocesses, which inherit sys.path): undo it
    sys.path[:] = _sys_path
    for _m in [m for m in sys.modules if m == "cv2" or m.startswith("cv2.")]:
        del sys.modules[_m]
    cv2 = None
    import imageio
import h5py
import hdf5plugin  # noqa: F401 - registers the blosc filter used by events.h5
from torch.utils.data import DataLoader, Dataset

from dsec_optical.dsec_utils import VoxelGrid

DATA_ROOT = Path("/home/geoffroyk/idnet/data")
CACHE_ROOT = DATA_ROOT / "flow_cache"

FLOW_TRAIN_RECORDINGS: List[str] = [
    "zurich_city_01_a",
    "zurich_city_02_a",
    "zurich_city_02_c",
    "zurich_city_02_e",
    "zurich_city_05_a",
    "zurich_city_05_b",
    "zurich_city_06_a",
    "zurich_city_07_a",
    "zurich_city_09_a",
    "zurich_city_10_a",
    "zurich_city_10_b",
    "zurich_city_11_a",
    "zurich_city_11_c",
]

_FLOW_VAL_RECORDINGS: List[str] = [
    "thun_00_a",
    "zurich_city_02_d",
    "zurich_city_03_a",
    "zurich_city_08_a",
    "zurich_city_11_b",
]

H_NATIVE, W_NATIVE = 480, 640


def _flow_dir(seq: str, data_root: Path = DATA_ROOT) -> Path:
    return data_root / "train_optical_flow" / seq / "flow"


def voxel_path(seq: str, bins: int, downsample: int, cache_root: Path = CACHE_ROOT, rep: str = "voxel") -> Path:
    return cache_root / seq / f"{rep}{bins}_{H_NATIVE // downsample}x{W_NATIVE // downsample}.npy"


def flip_polarity(vox, hist=False):
    """Polarity swap of voxel grids (sign) or of event histograms (ON <-> OFF channel of each bin), (..., C, H, W)."""
    return vox.unflatten(-3, (-1, 2)).flip(-3).flatten(-4, -3) if hist else -vox


def build_recording(seq: str, bins: int, downsample: int,
                    data_root: Path = DATA_ROOT, cache_root: Path = CACHE_ROOT, rep: str = "voxel") -> str:
    torch.set_num_threads(2)
    out = voxel_path(seq, bins, downsample, cache_root, rep)
    if out.exists():
        return f"{seq}: exists, skipped"
    out.parent.mkdir(parents=True, exist_ok=True)

    ts = np.loadtxt(_flow_dir(seq, data_root) / "forward_timestamps.txt", delimiter=",", dtype="int64")
    n = len(ts)
    assert n == len(list((_flow_dir(seq, data_root) / "forward").glob("*.png"))), seq
    ev_dir = data_root / "train_events" / seq / "events" / "left"
    h, w = H_NATIVE // downsample, W_NATIVE // downsample

    tmp = out.with_suffix(".tmp.npy")
    nc = 2 * bins if rep == "hist" else bins
    vox = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(n, nc, h, w))
    valid = np.zeros(n, dtype=bool)
    peak = 0
    from dsec_optical.loader_dsec import EventSlicer  # (imports cv2: builder only)
    grid = VoxelGrid((bins, H_NATIVE, W_NATIVE), normalize=True)
    with h5py.File(ev_dir / "events.h5", "r") as f, h5py.File(ev_dir / "rectify_map.h5", "r") as fr:
        slicer = EventSlicer(f)
        rect = fr["rectify_map"][()]
        for j in range(n):
            ev = slicer.get_events(int(ts[j, 0]), int(ts[j, 1]))
            if ev is None or len(ev["t"]) < 2 or ev["t"][-1] == ev["t"][0]:
                vox[j] = 0
                continue
            xy = rect[ev["y"], ev["x"]]
            if rep == "hist":
                x, y = (np.floor(xy[:, i] + 0.5).astype(np.int64) for i in (0, 1))
                b = np.clip((ev["t"].astype(np.int64) - ts[j, 0]) * bins // (ts[j, 1] - ts[j, 0]), 0, bins - 1)
                c = 2 * b + 1 - ev["p"].astype(np.int64)        # ON (p = 1) then OFF channel of each time bin
                k = (x >= 0) & (x < W_NATIVE) & (y >= 0) & (y < H_NATIVE)
                g = np.bincount((c[k] * h + y[k] // downsample) * w + x[k] // downsample, minlength=nc * h * w)
                peak = max(peak, int(g.max()))
                vox[j] = g.reshape(nc, h, w).astype(np.float16)     # exact up to 2048 events
                valid[j] = True
                continue
            t = (ev["t"] - ev["t"][0]).astype("float32")
            g = grid.convert({
                "p": torch.from_numpy(ev["p"].astype("float32")),
                "t": torch.from_numpy(t / t[-1]),
                "x": torch.from_numpy(xy[:, 0].astype("float32")),
                "y": torch.from_numpy(xy[:, 1].astype("float32")),
            })
            if downsample > 1:
                g = F.avg_pool2d(g[None], downsample)[0]
            vox[j] = g.numpy().astype(np.float16)
            valid[j] = True
    vox.flush()
    del vox
    vp = out.parent / "valid.npy"
    if vp.exists():     # (shared by all the caches of the recording)
        assert np.array_equal(np.load(vp), valid), f"{seq}: valid samples differ from {vp}"
    else:
        np.save(vp, valid)
    os.replace(tmp, out)
    return f"{seq}: {valid.sum()}/{n} valid samples" + (f", max {peak} events per cell" if rep == "hist" else "")


class CachedFlowDataset(Dataset):
    """Samples of (voxel (BINS, h, w) float32, flow (2, 480, 640), mask (1, 480, 640) bool, recording idx);
    ``rep="hist"``: event histograms (2 * BINS, h, w) instead of the voxel grid.

    ``hflip``: random horizontal flip (p=0.5) of voxel + GT, negating u — the only
    augmentation of the old pipeline. ``vflip``: random vertical flip (p=0.5), negating v
    (both together also give 180-degree rotations). ``strong_aug``: also polarity swap (p=0.5,
    flow unchanged), event gain U(0.7, 1.3), and zoom-in (p=0.5): a random crop of 1/s of the
    frame, s ~ U(1, 1.3), resized back (voxel bilinear, GT nearest, flow * s).
    ``cont[k]``: item k directly follows item k-1 in time (same recording, no gap).
    """

    def __init__(self, recordings: List[str], bins: int = 15, downsample: int = 2,
                 hflip: bool = False, vflip: bool = False, strong_aug: bool = False,
                 data_root: Path = DATA_ROOT, cache_root: Path = CACHE_ROOT, rep: str = "voxel"):
        self.recordings, self.rep = list(recordings), rep
        self.paths = [voxel_path(s, bins, downsample, cache_root, rep) for s in self.recordings]
        self.pngs = [sorted((_flow_dir(s, data_root) / "forward").glob("*.png")) for s in self.recordings]
        self.items, self.cont = [], []
        for r, s in enumerate(self.recordings):
            valid = np.load(cache_root / s / "valid.npy")
            assert len(valid) == len(self.pngs[r]), s
            ts = np.loadtxt(_flow_dir(s, data_root) / "forward_timestamps.txt", delimiter=",", dtype="int64")
            for j in np.nonzero(valid)[0]:
                self.cont.append(bool(self.items) and self.items[-1] == (r, j - 1) and ts[j, 0] == ts[j - 1, 1])
                self.items.append((r, j))
        self.hflip, self.vflip, self.strong_aug = hflip, vflip, strong_aug
        self._mm = {}

    def __len__(self):
        return len(self.items)

    def draw_aug(self):
        """Random augmentation parameters (one draw is shared by all windows of a sequence)."""
        a = {"hflip": self.hflip and random.random() < 0.5, "vflip": self.vflip and random.random() < 0.5}
        if self.strong_aug:
            a["pol"] = random.random() < 0.5
            a["gain"] = random.uniform(0.7, 1.3)
            a["zoom"] = (random.uniform(1.0, 1.3), random.random(), random.random()) if random.random() < 0.5 else None
        return a

    def __getitem__(self, i):
        return self.load(i, self.draw_aug())

    def load(self, i, aug):
        r, j = self.items[i]
        if r not in self._mm:  # opened lazily, once per worker process
            self._mm[r] = np.load(self.paths[r], mmap_mode="r")
        vox = np.asarray(self._mm[r][j], dtype=np.float32)
        if cv2 is not None:
            png = cv2.imread(str(self.pngs[r][j]), cv2.IMREAD_UNCHANGED)[..., ::-1]  # BGR -> RGB
        else:
            png = imageio.imread(str(self.pngs[r][j]), format="PNG-FI")
        mask = png[..., 2] == 1
        flow = (png[..., :2].astype(np.float32) - 32768.0) / 128.0
        flow[~mask] = 0.0
        flow = flow.transpose(2, 0, 1)
        mask = mask[None]
        if aug["hflip"]:
            vox, flow, mask = vox[..., ::-1], flow[..., ::-1].copy(), mask[..., ::-1]
            flow[0] = -flow[0]
        if aug["vflip"]:
            vox, flow, mask = vox[..., ::-1, :], flow[..., ::-1, :].copy(), mask[..., ::-1, :]
            flow[1] = -flow[1]
        vox, flow, mask = (torch.from_numpy(np.ascontiguousarray(a)) for a in (vox, flow, mask))
        if aug.get("pol"):
            vox = flip_polarity(vox, self.rep == "hist")
        if "gain" in aug:
            vox = vox * aug["gain"]
        if aug.get("zoom"):
            s, oy, ox = aug["zoom"]
            (h, w), (H, W) = vox.shape[-2:], flow.shape[-2:]
            ch, cw = round(h / s), round(w / s)
            y0, x0 = int(oy * (h - ch)), int(ox * (w - cw))
            f = H // h
            vox = F.interpolate(vox[None, :, y0:y0 + ch, x0:x0 + cw], size=(h, w), mode="bilinear",
                                align_corners=False)[0]
            crop = lambda t: F.interpolate(t[None, :, f * y0:f * (y0 + ch), f * x0:f * (x0 + cw)].float(),  # noqa: E731
                                           size=(H, W), mode="nearest")[0]
            flow, mask = crop(flow) * (W / (f * cw)), crop(mask).bool()
        return vox, flow, mask, r


class FlowSequenceDataset(Dataset):
    """K temporally consecutive windows of a CachedFlowDataset (for carrying the SNN state across
    windows), all with the same augmentation draw. Items: (K, ...) stacked tensors + recording idx."""

    def __init__(self, base: CachedFlowDataset, K: int):
        self.base, self.K = base, K
        run, self.starts = 0, []
        for k, c in enumerate(base.cont):   # run = number of consecutive windows ending at k
            run = run + 1 if c else 1
            if run >= K:
                self.starts.append(k - K + 1)

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        aug = self.base.draw_aug()
        out = [self.base.load(self.starts[i] + k, aug) for k in range(self.K)]
        return tuple(torch.stack([o[n] for o in out]) for n in range(3)) + (out[0][3],)


class GPUFlowLoader:
    """The whole CachedFlowDataset on the GPU (voxels fp16, GT int16 = 1/128 px as in the PNGs, bool masks), loaded
    once with DataLoader workers. Iterating gives the same batches as a DataLoader; with ``train`` they are shuffled
    and augmented on the GPU, with the dataset's augmentations (hflip, vflip, strong_aug) drawn per sample."""

    def __init__(self, ds: CachedFlowDataset, batch_size: int, device, train: bool, workers: int = 8):
        self.dataset, self.batch_size, self.device, self.train = ds, batch_size, device, train
        self.aug, self.hist = (ds.hflip, ds.vflip, ds.strong_aug), ds.rep == "hist"
        ds.hflip = ds.vflip = ds.strong_aug = False     # raw samples in the cache
        out = []
        for vox, flow, mask, r in DataLoader(ds, batch_size=32, num_workers=workers):
            out.append((vox.to(device).half(), (flow.to(device) * 128).round().short(), mask.to(device), r.to(device)))
        self.vox, self.flow, self.mask, self.rec = (torch.cat(t) for t in zip(*out))
        self.kd = None

    @torch.no_grad()
    def set_teacher(self, predict, support):
        """Teacher flow predict(vox) -> (B, 2, 480, 640) of the raw samples, kept on the pixels with events, without GT,
        inside ``support`` (480, 640); batches then hold flow (B, 4, ...) = GT + teacher, mask (B, 2, ...)."""
        kd, km = [], []
        for i in range(0, len(self.vox), 32):
            vox = self.vox[i:i + 32].float()
            kd.append((predict(vox) * 128).round().clamp(-32768, 32767).short())
            ev = (vox.abs().amax(1, keepdim=True) > 0).repeat_interleave(2, 2).repeat_interleave(2, 3)
            km.append(ev & ~self.mask[i:i + 32] & support)
        self.kd, self.kd_mask = torch.cat(kd), torch.cat(km)

    def __len__(self):
        return len(self.dataset) // self.batch_size if self.train else -(-len(self.dataset) // self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        order = torch.randperm(n, device=self.device) if self.train else torch.arange(n, device=self.device)
        for i in range(len(self)):
            idx = order[i * self.batch_size:(i + 1) * self.batch_size]
            vox, flow, mask = self.vox[idx].float(), self.flow[idx].float() / 128, self.mask[idx]
            if self.kd is not None:     # GT and teacher flow, augmented together
                flow = torch.cat([flow, self.kd[idx].float() / 128], 1)
                mask = torch.cat([mask, self.kd_mask[idx]], 1)
            if self.train:
                vox, flow, mask = self.augment(vox, flow, mask)
            yield vox, flow, mask, self.rec[idx]

    def augment(self, vox, flow, mask):
        hflip, vflip, strong = self.aug
        B, dev = len(vox), vox.device
        u = lambda: torch.rand(B, device=dev)  # noqa: E731
        fx = torch.where(u() < 0.5, -1.0, 1.0) if hflip else torch.ones(B, device=dev)
        fy = torch.where(u() < 0.5, -1.0, 1.0) if vflip else torch.ones(B, device=dev)
        s, cx, cy = torch.ones(B, device=dev), torch.zeros(B, device=dev), torch.zeros(B, device=dev)
        if strong:
            s = torch.where(u() < 0.5, 1.0 + 0.3 * u(), 1.0)
            cx, cy = (2 * u() - 1) * (1 - 1 / s), (2 * u() - 1) * (1 - 1 / s)
            pol, gain = (u() < 0.5).view(B, 1, 1, 1), (0.7 + 0.6 * u()).view(B, 1, 1, 1)
            vox = torch.where(pol, flip_polarity(vox, self.hist), vox) * gain
        z = torch.zeros(B, device=dev)
        theta = torch.stack([fx / s, z, cx, z, fy / s, cy], 1).view(B, 2, 3)
        vox = F.grid_sample(vox, F.affine_grid(theta, vox.shape, align_corners=False), align_corners=False)
        n, gt = flow.shape[1], torch.cat([flow, mask.float()], 1)
        gt = F.grid_sample(gt, F.affine_grid(theta, gt.shape, align_corners=False), mode="nearest", align_corners=False)
        scale = (s[:, None] * torch.stack([fx, fy], 1)).repeat(1, n // 2).view(B, n, 1, 1)
        return vox, gt[:, :n] * scale, gt[:, n:] > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bins", type=int, default=15)
    ap.add_argument("--downsample", type=int, default=2)
    ap.add_argument("--workers", type=int, default=18)
    ap.add_argument("--rep", choices=["voxel", "hist"], default="voxel", help="hist: event histograms (ON, OFF counts per bin)")
    ap.add_argument("--seqs", nargs="*", default=FLOW_TRAIN_RECORDINGS + _FLOW_VAL_RECORDINGS)
    args = ap.parse_args()
    # biggest recordings first so the pool tail is short
    seqs = sorted(args.seqs, key=lambda s: -len(np.loadtxt(_flow_dir(s) / "forward_timestamps.txt", delimiter=",")))
    with Pool(args.workers) as pool:
        for msg in pool.starmap(build_recording, [(s, args.bins, args.downsample, DATA_ROOT, CACHE_ROOT, args.rep) for s in seqs]):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
