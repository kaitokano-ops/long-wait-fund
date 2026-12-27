// Runs the page's own scripts against a tiny stand-in for the browser, to catch script errors.
const fs = require('fs');
const html = fs.readFileSync(process.argv[2], 'utf8');
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const els = {};
const el = id => els[id] || (els[id] = { id, value: id === '#cDog' ? '6' : '4', textContent: '', innerHTML: '', hidden: false, dataset: {},
  addEventListener() {}, setAttribute() {}, showModal() {}, close() {} });
const form = { type: '1', age: '24', gender: '1', breed: 'common', size: '2', fur: '1', vaccinated: '2', dewormed: '2', sterilized: '2', health: '1',
  quantity: '1', fee: '0', photos: '1', videos: '0', desc_words: '15', has_name: '1' };
global.document = { querySelector: el, querySelectorAll: () => [], addEventListener() {}, createElement: () => ({}), head: { appendChild() {} } };
global.self = global;
global.localStorage = { getItem: () => null, setItem() {} };
global.FormData = class { forEach(f) { Object.entries(form).forEach(([k, v]) => f(v, k)); } };
new Function(scripts.join('\n'))();
const cards = (els['#pets'].innerHTML.match(/class="card"/g) || []).length;
console.log('pet cards:', cards, '| rescuer:', els['#rDays'].textContent, els['#rLong'].textContent, els['#rGoal'].textContent);
console.log('tips:', els['#rTips'].innerHTML.replace(/<[^>]+>/g, ' ').trim());
console.log('note:', els['#demoNote'].textContent);
console.log('first card:', els['#pets'].innerHTML.split('</div></div>')[0].replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim());
const meets = (els['#meetList'].innerHTML.match(/data-meet=/g) || []).length;
console.log('free:', els['#poolNote'].textContent, '| meet cards:', meets);
els['#botDemo'].onclick();
console.log('bot demo:', els['#botOut'].textContent);
console.log('photo:', els['#phMeans'].textContent.slice(0, 160), '| rows', (els['#pcv'].innerHTML.match(/<tr>/g) || []).length);
console.log('filter note:', els['#botHow'].textContent.slice(0, 120));
if (cards !== 12 || meets !== 6 || !/not counted/.test(els['#botOut'].textContent)) process.exit(1);
