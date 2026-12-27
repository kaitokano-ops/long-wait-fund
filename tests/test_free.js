// Checks the visit score on a few hand-written sessions and the photo rank helper.
const fs = require('fs');
const src = fs.readFileSync(__dirname + '/../site/core.js', 'utf8') + '\nmodule.exports = { genuine, speedCv };';
const m = { exports: {} }; new Function('module', src)(m);
const { genuine, speedCv } = m.exports, B = JSON.parse(fs.readFileSync(process.argv[2]));
const P = require('../site/photo.js');
const wob = Array.from({ length: 40 }, (_, i) => [i * 7 + 20 * Math.sin(i), 100 + 15 * Math.cos(i * 1.7), i * 16 + (i % 3) * 9]);
const line = Array.from({ length: 30 }, (_, i) => [i * 10, 50, i * 16]);
const cases = [
  ['desktop reader, 8 s, wobbly pointer', { dwell: 8, moves: 40, cv: speedCv(wob), correct: true, webdriver: false }, true],
  ['phone reader, 6 s, 3 touches', { dwell: 6, moves: 3, cv: 0, correct: true, webdriver: false }, true],
  ['quick phone reader, 3 s', { dwell: 3, moves: 2, cv: 0, correct: true, webdriver: false }, null],
  ['instant script', { dwell: 0.05, moves: 0, cv: 0, correct: true, webdriver: false }, false],
  ['headless browser, 2 s', { dwell: 2, moves: 0, cv: 0, correct: true, webdriver: true }, false],
  ['script with straight pointer, 5 s', { dwell: 5, moves: 30, cv: speedCv(line), correct: true, webdriver: false }, false],
  ['person, wrong answer', { dwell: 9, moves: 30, cv: 0.8, correct: false, webdriver: false }, false],
];
let bad = 0;
for (const [name, s, want] of cases) {
  const g = genuine(B, s);
  if (want !== null && g.counted !== want) bad++;
  console.log(name.padEnd(36), 'score', g.p.toFixed(3), g.counted ? 'counted' : 'not counted', want === null ? '(no expectation)' : g.counted === want ? 'ok' : 'UNEXPECTED');
}
const H = { b: 30, w: [1, -1], score_percentiles: Array.from({ length: 21 }, (_, i) => 20 + i * 2) };
console.log('rank checks', P.scoreRank(H, 10), P.scoreRank(H, 40), P.scoreRank(H, 59), P.scoreRank(H, 99), 'score', P.headScore(H, [5, 2]), 'cv line', speedCv(line).toFixed(3), 'cv wobble', speedCv(wob).toFixed(3));
process.exit(bad ? 1 : 0);
