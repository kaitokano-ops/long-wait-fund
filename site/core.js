// Shared logic: runs the exported tree model in the browser (no server, no inference cost).
function leafValue(t, x) {
  while (Array.isArray(t)) {
    const v = x[t[0]];
    t = (v == null || Number.isNaN(v)) ? (t[4] ? t[2] : t[3]) : (Math.fround(v) < Math.fround(t[1]) ? t[2] : t[3]);
  }
  return t;
}
function predictProba(M, x) {
  const k = M.num_class, m = new Array(k).fill(0);
  M.trees.forEach((t, i) => { m[i % k] += leafValue(t, x); });
  const mx = Math.max(...m), e = m.map(v => Math.exp(v - mx)), s = e.reduce((a, b) => a + b, 0);
  return e.map(v => v / s);
}
function featureVector(M, p) {
  const share = p.breed === 'specific' ? M.breed_share.specific : (p.type === 1 ? M.breed_share.common_dog : M.breed_share.common_cat);
  const f = { type: p.type, age: p.age, gender: p.gender, size: p.size, fur: p.fur, vaccinated: p.vaccinated, dewormed: p.dewormed,
    sterilized: p.sterilized, health: p.health, quantity: p.quantity, fee: p.fee, photos: p.photos, videos: p.videos,
    desc_words: p.desc_words, has_name: p.has_name, breed_share: Math.round(share * 1e4) / 1e4 };
  return M.features.map(n => f[n]);
}
function assess(M, p, cost) {
  const pr = predictProba(M, featureVector(M, p));
  const days = pr.reduce((a, v, i) => a + v * M.class_days[i], 0);
  const perDay = (p.type === 1 ? cost.dog : cost.cat) * Math.max(1, p.quantity);
  return { proba: pr, longWait: pr[M.num_class - 1], days, goal: Math.round(days * perDay / 5) * 5 };
}
// Profile changes a rescuer controls. Shown as "similar profiles waited about N days less", never as a promise.
function tips(M, p, cost) {
  const base = assess(M, p, cost).days, out = [];
  const tryIt = (label, change) => {
    const d = base - assess(M, Object.assign({}, p, change), cost).days;
    if (d >= 1) out.push({ label, days: d });
  };
  if (p.photos < 5) tryIt('Add photos (5 or more)', { photos: 5 });
  if (p.desc_words < 80) tryIt('Write a fuller description (about 80 words)', { desc_words: 80 });
  if (!p.has_name) tryIt('Give the pet a name', { has_name: 1 });
  if (p.vaccinated !== 1) tryIt('Vaccinate and say so on the profile', { vaccinated: 1 });
  if (p.dewormed !== 1) tryIt('Deworm and say so on the profile', { dewormed: 1 });
  if (p.videos < 1) tryIt('Add a short video', { videos: 1 });
  return out.sort((a, b) => b.days - a.days).slice(0, 3);
}
// Free-help visits: a score for "this looks like a person". Weights come from bot_filter.py (simulated sessions).
function speedCv(pts) {
  const v = [];
  for (let i = 1; i < pts.length; i++) {
    const dt = pts[i][2] - pts[i - 1][2];
    if (dt > 0) v.push(Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]) / dt);
  }
  if (v.length < 2) return 0;
  const m = v.reduce((a, b) => a + b, 0) / v.length;
  return m ? Math.sqrt(v.reduce((a, b) => a + (b - m) * (b - m), 0) / v.length) / m : 0;
}
function genuine(B, s) {
  const f = [Math.log(Math.max(0.01, s.dwell)), Math.log(1 + s.moves), s.moves >= 5 && s.cv < 0.15 ? 1 : 0, s.correct ? 1 : 0, s.webdriver ? 1 : 0];
  const p = 1 / (1 + Math.exp(-f.reduce((a, v, i) => a + v * B.w[i], B.b)));
  return { p, counted: p >= B.threshold && !!s.correct };
}
