# Spiking optical flow on DSEC (INT8)

Fully spiking networks (SpikingJelly) with INT8 weights: the SiLIF model of the first release, and 4 LIF models in two sizes and with two input types.

| checkpoint | model | input | params | val EPE | spike rate | A100 | H200 |
|---|---|---|---|---|---|---|---|
| `h200_p3_int8_D_j33273.pt` | SiLIF (first release) | voxel grid | 973k | 1.490 | 16.7% | 1.70 ms | 1.09 ms |
| `int8_lif_L_j33568.pt` | LIF, Big | voxel grid | 722k | 0.903 | 8.4% | 0.63 ms | 0.37 ms |
| `int8_lif_S_j33568.pt` | LIF, Small | voxel grid | 207k | 1.079 | 9.9% | 0.54 ms | 0.28 ms |
| `int8_lif_L_hist_j33579.pt` | LIF, Big | histogram | 714k | 0.918 | 7.8% | 0.62 ms | 0.37 ms |
| `int8_lif_S_distill_hist_j33579.pt` | LIF, Small | histogram | 203k | 1.139 | 11.8% | 0.53 ms | 0.27 ms |

- **Input:** one 100 ms window of events at 240×320. The voxel grid has 15 time bins. The histogram holds the ON and OFF event counts in 5 bins of 20 ms (10 channels).
- **Output:** flow at 480×640, in pixels.
- **Val EPE:** mean over all GT pixels of the 5 DSEC val recordings.
- **Small histogram model:** distilled from the Big histogram one.
- **Latency:** batch 1, measured with the fast path of section 4. The weights take INT8 values but the GPU computes in fp16, so this is not INT8 execution.

## 1. Dependencies

```bash
conda env create -f environment.yml
conda activate qflownet
```

Runs on GPU or CPU. Section 4 needs a GPU.

## 2. Data

Download `train_events.zip` and `train_optical_flow.zip` from https://dsec.ifi.uzh.ch/dsec-datasets/download/ and unzip both in the same folder `<DSEC>`.

Set `DATA_ROOT = Path("<DSEC>")` in `code/dsec_optical/flow_cache.py`.

Build the cache from `code/` (CPU), only for the input you use: the voxel grid for the SiLIF model and the LIF voxel models, the histogram for the LIF histogram models. Both go in `<DSEC>/flow_cache/`.

```bash
python -m dsec_optical.flow_cache --bins 15 --downsample 2 --workers 18             # voxel grid, ~10 min, 18 GB
python -m dsec_optical.flow_cache --rep hist --bins 5 --downsample 2 --workers 18   # histogram, ~5 min, 12 GB
```

Check the voxel grid:

```bash
python -c "
from dsec_optical.flow_cache import CachedFlowDataset as D, FLOW_TRAIN_RECORDINGS as T, _FLOW_VAL_RECORDINGS as V
print(len(D(T)), len(D(V)), D(V)[-1][0].shape)"
```

should print `6013 2157 torch.Size([15, 240, 320])`.

Check the histogram:

```bash
python -c "
from dsec_optical.flow_cache import CachedFlowDataset as D, FLOW_TRAIN_RECORDINGS as T, _FLOW_VAL_RECORDINGS as V
print(len(D(T, bins=5, rep='hist')), len(D(V, bins=5, rep='hist')), D(V, bins=5, rep='hist')[-1][0].shape)"
```

should print `6013 2157 torch.Size([10, 240, 320])`.

## 3. Inference

Plain PyTorch, CPU or GPU, from `code/`. The checkpoint tells which model to build and which input to load.

```python
import torch
from types import SimpleNamespace
from train_fast_flow import apply_qat, build_model, dataset_kwargs
from dsec_optical.flow_cache import CachedFlowDataset

CKPT = "../checkpoint/int8_lif_L_j33568.pt"     # or any checkpoint of the table

dev = "cuda" if torch.cuda.is_available() else "cpu"
ck = torch.load(CKPT, map_location=dev, weights_only=False)
a = SimpleNamespace(**ck["args"])
model = build_model(a)
apply_qat(model, a.qat_bits, a.qat_act_bits)
model.load_state_dict(ck["model"])
model.to(dev).eval()

ds = CachedFlowDataset(["zurich_city_08_a"], **dataset_kwargs(a))   # voxel grid or histogram
x, gt, valid, _ = ds[0]                   # x (15 or 10, 240, 320)
with torch.no_grad():
    flow = model(x[None].to(dev))[0]      # (1, 2, 480, 640), pixels

epe = (flow[0].cpu() - gt).norm(dim=0)[valid[0]].mean()
print(epe)
```

The EPE of a single window can differ by up to 0.1 px between CPU and GPU, because rounding differences flip a few spikes. Over a whole recording the results agree (see section 4).

## 4. Fast inference on GPU (latency)

The latencies in the table come from this path: fp16, batch norm folded into the convolutions, `torch.compile` and a CUDA graph. Plain PyTorch (section 3) takes about 7.5 ms per window on the A100 for the LIF models, 9 ms for the SiLIF model. From `code/`:

```python
import torch
from dsec_optical.flow_cache import CachedFlowDataset
from train_fast_flow import dataset_kwargs
from visualize_dsec_flow_video import load_fast_flow_runner

CKPT = "../checkpoint/int8_lif_L_j33568.pt"     # or any checkpoint of the table

run, _ = load_fast_flow_runner(CKPT, torch.device("cuda"))
ds = CachedFlowDataset(["zurich_city_08_a"], **dataset_kwargs(run.args))
epe, times = 0, []
for i in range(len(ds)):
    x, gt, valid, _ = ds[i]
    flow, ms = run(x[None])               # flow (2, 480, 640), no batch dimension
    times.append(ms)
    epe += (flow.cpu() - gt).norm(dim=0)[valid[0]].mean().item()

t = sorted(times[50:])                    # the first 50 windows are warm-up
print("EPE", epe / len(ds))
print("median ms", t[len(t) // 2])
```

On an A100 (SXM4 40GB) you should get:

| checkpoint | EPE | median ms |
|---|---|---|
| `h200_p3_int8_D_j33273.pt` | 1.427 | 1.70 |
| `int8_lif_L_j33568.pt` | 0.888 | 0.63 |
| `int8_lif_S_j33568.pt` | 1.056 | 0.54 |
| `int8_lif_L_hist_j33579.pt` | 0.895 | 0.62 |
| `int8_lif_S_distill_hist_j33579.pt` | 1.113 | 0.53 |

- **EPE:** zurich_city_08_a only, so it differs from the val EPE of the first table. Plain PyTorch (section 3) gives the same EPE within 0.003 over this recording, on GPU or CPU.
- **Time:** the model only, without the cache loading or the copy to the GPU. Use a GPU that nobody else is using.

## Figure and video

Figure of the 5 val recordings, from `code/`:

```bash
python plot_fast_flow.py --ckpt ../checkpoint/int8_lif_L_j33568.pt
```

Video on one val recording, with the EPE and the latency (GPU):

```bash
python visualize_dsec_flow_video.py --fast_ckpt ../checkpoint/int8_lif_L_j33568.pt \
    --val_seq zurich_city_08_a --out_mp4 out.mp4 --out_gif out.gif
```

Val recordings: thun_00_a, zurich_city_02_d, zurich_city_03_a, zurich_city_08_a, zurich_city_11_b.

