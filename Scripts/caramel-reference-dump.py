# Usage: <caramel-2 checkout>/.venv/bin/python -I Scripts/caramel-reference-dump.py <caramel-2 checkout> <out folder>
# Writes tokens.json, meta.json and reference.safetensors for CaramelParityTests (CARAMEL_FIXTURES).
"""Reference values for the Swift port: run with -I, src path as argv[1], out dir argv[2]."""
import sys, json, shutil
sys.path.insert(0, sys.argv[1])
OUT = sys.argv[2]
import numpy as np, mlx.core as mx
import caramel as C
shutil.which = lambda *_a, **_k: None          # mastering without the ffmpeg opus round trip
C.Path.exists = (lambda orig: (lambda self: False if str(self) == "/opt/homebrew/bin/ffmpeg" else orig(self)))(C.Path.exists)
from pathlib import Path
eng = C.CaramelEngine(Path(sys.argv[1]) / "weights")

texts = ["Hey, um... I'm Caramel. This is actually my voice.",
         "I did. <p:500> I, um... I still can't believe it.",
         "(warm, smiling, cheerful tone)Wait, hold on... you actually got the apartment?",
         "Café déjà vu — naïve 42 ½ émoji 🙂 end.<p:900>"]
json.dump({"texts": texts, "ids": [eng.tokenizer.encode(t) for t in texts]}, open(f"{OUT}/tokens.json", "w"))

t, w, zero = C._guidance_schedule(16)
arrays = {"sched_t": mx.array(t), "sched_w": mx.array(w)}
dts, ws, temb, _ = eng._get_schedule(16)
arrays["time_table"] = temb.astype(mx.float32)

text = texts[0]; voice = "caramel-2-female"
lm_h, res_h, pc, caches, prefix_len, cap, cache_len = eng._prepare_prefix(text, voice, "normal", "cosine125_180")
arrays["lm_h"] = lm_h.astype(mx.float32); arrays["res_h"] = res_h.astype(mx.float32)
mx.random.seed(697)
arrays["noise"] = mx.random.normal((cap, 1, 4, 64), dtype=mx.bfloat16).astype(mx.float32)
patches = list(eng._patches(text, voice, 697, 16, "normal", "cosine125_180"))
seq = mx.concatenate(patches, axis=1)
arrays["patches"] = seq.astype(mx.float32)
raw = eng.vocoder.decode(seq)
arrays["wav_raw"] = mx.array(raw)
arrays["wav_master"] = mx.array(C._master_audio(raw))
# streaming decode of the same latents, 2 patches at a time
state = {}; parts = []
for i in range(0, len(patches), 2):
    parts.append(eng.vocoder.decode(mx.concatenate(patches[i:i+2], axis=1), state))
arrays["wav_stream"] = mx.array(np.concatenate(parts))
# best of 4
cands = eng._patches_batch(text, voice, 697, 16, "normal", "cosine125_180", 4)
dec = []
for k, (p, stopped) in enumerate(cands):
    wv = eng.vocoder.decode(p)
    dec.append((np.array(p.astype(mx.float32)), wv, stopped))
    arrays[f"cand{k}_patches"] = p.astype(mx.float32); arrays[f"cand{k}_wav"] = mx.array(wv)
best = C._score_candidates(dec, eng.voices[voice]["vec"])
meta = {"cap": cap, "prefix_len": prefix_len, "cache_len": cache_len, "patch_count": len(patches),
        "stopped": [bool(s) for _, _, s in dec], "best": best, "zero": zero}
json.dump(meta, open(f"{OUT}/meta.json", "w"))
mx.save_safetensors(f"{OUT}/reference.safetensors", arrays)
print(meta)
