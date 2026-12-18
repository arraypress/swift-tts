# Usage: as caramel-reference-dump.py, into the same folder: flow.safetensors (one flow step) for flowStepMatches.
import sys
sys.path.insert(0, sys.argv[1]); OUT = sys.argv[2]
import numpy as np, mlx.core as mx
import caramel as C
from pathlib import Path
eng = C.CaramelEngine(Path(sys.argv[1]) / "weights")
m = eng.model
text = "Hey, um... I'm Caramel. This is actually my voice."
lm_h, res_h, pc, caches, prefix_len, cap, cache_len = eng._prepare_prefix(text, "caramel-2-female", "normal", "cosine125_180")
dts, ws, temb, zero = eng._get_schedule(16)
mu = mx.concatenate([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], axis=-1).reshape(1, 2, -1)
both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
cp = m.estimator.cond_proj(pc); both_cond = mx.concatenate([cp, cp], axis=0)
mx.random.seed(697); noise = mx.random.normal((cap, 1, 4, 64), dtype=mx.bfloat16)
x = noise[0]
vel = m.estimator.velocity(x, both_mu, temb[1], both_cond)
step = eng._get_flow_step(1)
x1 = step(x, both_mu, temb[1], both_cond, ws[1], dts[1])
xs = x
for j in range(zero, 16): xs = step(xs, both_mu, temb[j], both_cond, ws[j], dts[j])
mx.save_safetensors(f"{OUT}/flow.safetensors", {"dts": dts, "ws": ws, "vel": vel.astype(mx.float32), "x1": x1.astype(mx.float32),
    "pred0": xs.astype(mx.float32), "both_mu": both_mu.astype(mx.float32)})
print(np.array(dts).tolist()[:4], np.array(ws).tolist()[:4])
