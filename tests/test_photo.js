// Checks the browser network against Keras on reference inputs.
const fs = require('fs');
const tf = require('@tensorflow/tfjs');
const P = require('../site/photo.js');
const dir = process.argv[2];
(async () => {
  await tf.setBackend('cpu');
  const bin = fs.readFileSync(dir + '/backbone.bin');
  const net = P.buildNet(tf, JSON.parse(fs.readFileSync(dir + '/backbone.json')), bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.length));
  const xi = fs.readFileSync(dir + '/ref_input.bin'), ei = fs.readFileSync(dir + '/ref_embed.bin');
  const x = new Float32Array(xi.buffer.slice(xi.byteOffset, xi.byteOffset + xi.length));
  const ref = new Float32Array(ei.buffer.slice(ei.byteOffset, ei.byteOffset + ei.length));
  const n = ref.length / 1280, t0 = Date.now();
  const e = await P.embed(tf, net, tf.tensor4d(x, [n, 224, 224, 3])).data();
  let maxd = 0, dot = 0, a = 0, b = 0;
  for (let i = 0; i < e.length; i++) { maxd = Math.max(maxd, Math.abs(e[i] - ref[i])); dot += e[i] * ref[i]; a += e[i] * e[i]; b += ref[i] * ref[i]; }
  console.log('images', n, 'seconds', (Date.now() - t0) / 1000, 'max abs diff', maxd.toExponential(2), 'cosine', (dot / Math.sqrt(a * b)).toFixed(6), 'ref mean', (ref.reduce((s, v) => s + v, 0) / ref.length).toFixed(4));
  if (!(dot / Math.sqrt(a * b) > 0.999)) process.exit(1);
})();
