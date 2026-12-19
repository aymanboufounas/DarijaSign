// Exercise the actual TypeScript queue with browser speech APIs stubbed.
// Run after `npm ci` in frontend: node --test tests/test_autoSpeech.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const ts = require('../frontend/node_modules/typescript');
const source = fs.readFileSync(require('node:path').join(__dirname, '../frontend/src/autoSpeech.ts'), 'utf8');

function setup(voices = [{lang: 'ar-MA'}, {lang: 'en-US'}]) {
  const spoken = [], errors = [];
  let cancellations = 0;
  class Utterance { constructor(text) { this.text = text; } }
  const synth = {getVoices: () => voices, speak: (u) => spoken.push(u), cancel: () => cancellations++};
  const context = {exports: {}, window: {speechSynthesis: synth, SpeechSynthesisUtterance: Utterance},
    SpeechSynthesisUtterance: Utterance};
  vm.runInNewContext(ts.transpileModule(source, {compilerOptions: {module: ts.ModuleKind.CommonJS}}).outputText, context);
  return {api: context.exports, spoken, errors, cancelled: () => cancellations};
}

test('speaks each translation in order with an Arabic voice', () => {
  const {api, spoken, errors} = setup();
  api.speakAutomatically('سلام', 'darija', (e) => errors.push(e));
  api.speakAutomatically('شكرا', 'darija', (e) => errors.push(e));
  assert.equal(spoken.length, 1);
  assert.equal(spoken[0].lang, 'ar-MA');
  assert.equal(spoken[0].voice.lang, 'ar-MA');
  spoken[0].onend();
  assert.equal(spoken[1].text, 'شكرا');
  assert.equal(errors.length, 0);
});

test('bounds the queue and cancels pending speech', () => {
  const {api, spoken, errors, cancelled} = setup();
  for (const word of ['a', 'b', 'c', 'd', 'e']) api.speakAutomatically(word, 'english', (e) => errors.push(e));
  assert.equal(spoken.length, 1);
  spoken[0].onend();
  assert.equal(spoken[1].text, 'c'); // b was dropped when the queue filled
  api.stopAutomaticSpeech();
  spoken[1].onend(); // a late completion cannot restart the cancelled queue
  assert.equal(spoken.length, 2);
  assert.equal(cancelled(), 1);
  assert.equal(errors.length, 0);
});

test('reports a missing Arabic voice instead of using an unrelated voice', () => {
  const {api, spoken, errors} = setup([{lang: 'en-US'}]);
  api.speakAutomatically('سلام', 'darija', (e) => errors.push(e));
  assert.equal(spoken.length, 0);
  assert.match(errors[0], /Arabic/);
});
