import time
import torch
from types import SimpleNamespace
from train_fast_flow import apply_qat, build_model

ck = torch.load("../checkpoint/h200_p3_int8_D_j33273.pt", map_location="cpu", weights_only=False)
a = SimpleNamespace(**ck["args"])
model = build_model(a)
apply_qat(model, a.qat_bits, a.qat_act_bits)
model.load_state_dict(ck["model"])
model.eval()

torch.manual_seed(0)
x = torch.randn(1, 15, 240, 320) * (torch.rand(1, 15, 240, 320) < 0.5)   # fake events

times = []
with torch.no_grad():
    for _ in range(10):
        s = time.perf_counter()
        flow = model(x)[0]
        times.append(1000 * (time.perf_counter() - s))

print("shape", tuple(flow.shape))
print("mean |flow|", flow.abs().mean().item())
print("mean u, v", flow[0, 0].mean().item(), flow[0, 1].mean().item())
print("median ms", sorted(times)[len(times) // 2])
print("saved val EPE", ck["val"]["epe"])
