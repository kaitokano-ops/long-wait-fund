// Photo appeal score in the browser: public MobileNetV2 features + a small linear head trained on past listing photos.
function half2float(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * Math.pow(2, e - 15);
  }
  return out;
}
function buildNet(tf, spec, buffer) {
  const w = half2float(new Uint16Array(buffer));
  const steps = spec.ops.map(o => {
    if (o.t === 'save' || o.t === 'add') return o;
    const n = o.shape.reduce((a, b) => a * b, 1), nb = o.t === 'd' ? o.shape[2] : o.shape[3];
    return Object.assign({}, o, { w: tf.tensor4d(w.subarray(o.o, o.o + n), o.shape), b: tf.tensor1d(w.subarray(o.o + n, o.o + n + nb)) });
  });
  return { size: spec.input, steps };
}
// x: [n, size, size, 3] with values from -1 to 1. Returns [n, 1280].
function embed(tf, net, x) {
  return tf.tidy(() => {
    let saved = null;
    for (const o of net.steps) {
      if (o.t === 'save') { saved = x; continue; }
      if (o.t === 'add') { x = tf.add(x, saved); continue; }
      x = o.t === 'd' ? tf.depthwiseConv2d(x, o.w, o.s, 'same') : tf.conv2d(x, o.w, o.s, 'same');
      x = tf.add(x, o.b);
      if (o.relu) x = tf.clipByValue(x, 0, 6);
    }
    return tf.mean(x, [1, 2]);
  });
}
function headScore(head, e) {
  let s = head.b;
  for (let i = 0; i < head.w.length; i++) s += head.w[i] * e[i];
  return Math.max(1, Math.min(100, s));
}
// Share of past listing photos that scored lower (0 to 100), from the 21 stored percentiles.
function scoreRank(head, s) {
  const q = head.score_percentiles;
  if (s <= q[0]) return 0;
  for (let i = 1; i < q.length; i++) if (s <= q[i]) return Math.round(5 * (i - 1 + (s - q[i - 1]) / Math.max(1e-9, q[i] - q[i - 1])));
  return 100;
}
if (typeof module !== 'undefined') module.exports = { half2float, buildNet, embed, headScore, scoreRank };
