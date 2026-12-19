const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const ts = require('../frontend/node_modules/typescript');
const source = fs.readFileSync(require('node:path').join(__dirname, '../frontend/src/autoSpeech.ts'), 'utf8');

test('automatic speech uses ElevenLabs audio and can be stopped', async () => {
  const calls = [];
  const errors = [];
  const urls = [];
  const players = [];
  let finish;
  class Audio {
    constructor(url) { this.url = url; players.push(this); }
    play() { return Promise.resolve(); }
    pause() { this.paused = true; }
  }
  const context = {
    exports: {}, Audio,
    URL: {createObjectURL: () => 'blob:voice', revokeObjectURL: (url) => urls.push(url)},
    fetch: async (url, options) => {
      calls.push({url, options});
      return {ok: true, blob: async () => ({})};
    },
  };
  vm.runInNewContext(ts.transpileModule(source, {compilerOptions: {module: ts.ModuleKind.CommonJS}}).outputText, context);
  const api = context.exports;
  api.speakAutomatically('سلام', 'darija', 'George', (error) => errors.push(error));
  for (let i = 0; i < 5 && !players.length; i++) await new Promise(resolve => setImmediate(resolve));
  assert.equal(calls[0].url, '/api/speech');
  assert.deepEqual(JSON.parse(calls[0].options.body), {text: 'سلام', language: 'darija', voice: 'George'});
  assert.equal(players.length, 1);
  api.stopAutomaticSpeech();
  assert.equal(players[0].paused, true);
  assert.deepEqual(urls, ['blob:voice']);
  assert.deepEqual(errors, []);
});
