# Exports the public ImageNet MobileNetV2 (the same network photo_model.py uses) into two files a browser can run:
# backbone.json (list of steps) and backbone.bin (float16 weights, batch-norm folded into the convolutions).
# Also writes a few reference embeddings so the browser code can be checked against Keras.
import json
import sys
import numpy as np
import tensorflow as tf

out = sys.argv[1]
net = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, pooling="avg", weights="imagenet")
L = {l.name: l for l in net.layers}
ops, chunks, pos = [], [], 0


def fold(conv, bn, depthwise):
    w = L[conv].get_weights()[0].astype(np.float64)
    g, b, m, v = [a.astype(np.float64) for a in L[bn].get_weights()]
    s = g / np.sqrt(v + L[bn].epsilon)
    w = w * (s[None, None, :, None] if depthwise else s[None, None, None, :])
    return w, b - m * s


def add(conv, bn, relu, depthwise=False):
    global pos
    w, b = fold(conv, bn, depthwise)
    ops.append({"t": "d" if depthwise else "c", "s": int(L[conv].strides[0]), "shape": list(w.shape), "relu": relu, "o": pos})
    for a in (w, b):
        chunks.append(a.astype(np.float16).ravel())
        pos += a.size


add("Conv1", "bn_Conv1", True)
add("expanded_conv_depthwise", "expanded_conv_depthwise_BN", True, True)
add("expanded_conv_project", "expanded_conv_project_BN", False)
for k in range(1, 17):
    res = f"block_{k}_add" in L
    if res:
        ops.append({"t": "save"})
    add(f"block_{k}_expand", f"block_{k}_expand_BN", True)
    add(f"block_{k}_depthwise", f"block_{k}_depthwise_BN", True, True)
    add(f"block_{k}_project", f"block_{k}_project_BN", False)
    if res:
        ops.append({"t": "add"})
add("Conv_1", "Conv_1_bn", True)
np.concatenate(chunks).tofile(out + "/backbone.bin")
json.dump({"input": 224, "embedding": 1280, "ops": ops, "values": pos}, open(out + "/backbone.json", "w"), separators=(",", ":"))

rng = np.random.default_rng(1)
x = np.clip(rng.normal(0, 0.5, (3, 224, 224, 3)) + np.linspace(-1, 1, 224)[None, None, :, None], -1, 1).astype(np.float32)
e = net(x, training=False).numpy()
x.tofile(out + "/ref_input.bin")
e.astype(np.float32).tofile(out + "/ref_embed.bin")
print("ops", len(ops), "values", pos, "bin MB", round(pos * 2 / 1e6, 2), "ref embed mean", float(e.mean()))
