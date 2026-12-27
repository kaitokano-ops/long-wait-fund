// Checks that the browser code gives the same probabilities as the Python model.
const fs = require('fs');
const core = new Function(fs.readFileSync(__dirname + '/../site/core.js', 'utf8') + '; return {predictProba, assess, tips, featureVector};')();
const M = JSON.parse(fs.readFileSync(process.argv[2]));
const C = JSON.parse(fs.readFileSync(process.argv[2].replace('.json', '_check.json')));
let worst = 0;
C.X.forEach((x, i) => core.predictProba(M, x).forEach((v, j) => { worst = Math.max(worst, Math.abs(v - C.P[i][j])); }));
console.log('rows', C.X.length, 'largest difference from Python:', worst.toExponential(2));
const p = { type: 1, age: 36, gender: 1, size: 2, fur: 1, vaccinated: 2, dewormed: 2, sterilized: 2, health: 1, quantity: 1, fee: 0, photos: 1, videos: 0, desc_words: 10, has_name: 0, breed: 'common' };
const a = core.assess(M, p, { dog: 6, cat: 4 });
console.log('sample pet: long-wait chance', a.longWait.toFixed(3), 'days', a.days.toFixed(1), 'goal', a.goal, 'tips', JSON.stringify(core.tips(M, p, { dog: 6, cat: 4 })));
if (worst > 1e-4) process.exit(1);
