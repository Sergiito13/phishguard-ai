const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const load = name => fs.readFileSync(require("node:path").join(__dirname, name), "utf8");
require("./feedback.js");
const {create, ttl} = FeedbackDemo;
test("default, exact preview and explicit consent", () => {
  const s = create();
  assert.equal(s.read(), undefined);
  assert.throws(() => s.confirm(true));
  const preview = s.preview("expected_site");
  assert.equal(s.read(), undefined);
  for (const v of [undefined, false, "true", 1]) assert.throws(() => s.confirm(v));
  s.confirm(true);
  assert.equal(s.read(), preview);
  assert.deepEqual(JSON.parse(preview), {fixture:"synthetic-v22",reason:"expected_site"});
});
test("reject all arbitrary data and invalidate previous preview", () => {
  const s = create();
  for (const invalid of ["https://example.invalid/?secret=fake#demo", "other ", {}, [], 0, null]) {
    s.preview("other");
    assert.throws(() => s.preview(invalid), TypeError);
    assert.throws(() => s.confirm(true));
  }
  assert.equal(s.read(), undefined);
});
test("one report, bounded retention, and deletion of saved and unsaved data", () => {
  let now = 0;
  const s = create(() => now);
  s.preview("other"); s.confirm(true);
  assert.throws(() => s.preview("known_service")); assert.throws(() => s.confirm(true));
  now = ttl - 1; assert.ok(s.read());
  now = ttl; assert.equal(s.read(), undefined);
  s.clear(); assert.throws(() => s.confirm(true));
  s.preview("other"); s.confirm(true); s.clear();
  assert.equal(s.read(), undefined);
});
test("UI flow: preview, reset consent on change, save, delete and pagehide", () => {
  const els = Object.fromEntries([...load("index.html").matchAll(/id="([^"]+)"/g)].map(([,id])=>[id,{
    checked: false, value: "", textContent: "", listeners:{},
    addEventListener(event, callback) { this.listeners[event] = callback; },
  }]));
  const listeners = {};
  const win = {addEventListener(e, f){listeners[e]=f;},setInterval(){}};
  const ctx=vm.createContext({performance,document:{getElementById:id=>els[id]},window:win});
  vm.runInContext(load("feedback.js"),ctx);
  vm.runInContext(load("ui.js"),ctx);
  const {reason,consent,preview,save,status,erase}=els;
  const select = value => { reason.value=value; reason.listeners.change(); };
  const agree = () => { consent.checked=true; consent.listeners.change(); };
  assert.ok(save.disabled);
  select("expected_site"); assert.ok(preview.textContent); agree(); assert.ok(!save.disabled);
  select("other"); assert.equal(consent.checked,false); assert.ok(save.disabled);
  save.listeners.click(); assert.match(status.textContent,/No hay/);
  agree(); save.listeners.click(); assert.match(status.textContent,/guardado temporalmente/);
  erase.listeners.click(); assert.match(status.textContent,/No hay/);
  select("expected_site"); agree(); save.listeners.click(); listeners.pagehide();
  assert.match(status.textContent,/No hay/);
});
test("no unsolicited permissions, prechecked consent or external scripts", () => {
  const html=load("index.html");
  assert.match(html,/connect-src 'none'/);
  assert.match(html,/form-action 'none'/);
  assert.doesNotMatch(html,/<input[^>]*\bchecked\b|<form|<textarea/);
  assert.deepEqual([...html.matchAll(/<script src="([^"]+)"/g)].map(x=>x[1]),["feedback.js","ui.js"]);
});

test("entrypoint enforces exact synthetic preview, withdrawal, and no collection", () => {
  const handlers = {}, elements = {};
  const html = load("index.html");
  for (const [, id] of html.matchAll(/id="([^"]+)"/g)) {
    elements[id] = {
      checked: false, value: "", textContent: "", handlers: {},
      addEventListener(event, callback) { this.handlers[event] = callback; },
    };
  }
  let now = 0, tick, store;
  const deny = () => assert.fail("I/O is not allowed in the synthetic prototype");
  const ctx = vm.createContext({
    performance: { now: () => now },
    document: { getElementById: id => elements[id] },
    window: {
      addEventListener(event, callback) { handlers[event] = callback; },
      setInterval(callback) { tick = callback; },
    },
    fetch: deny, XMLHttpRequest: deny, WebSocket: deny,
    localStorage: { setItem: deny, getItem: deny },
    sessionStorage: { setItem: deny, getItem: deny },
    navigator: { sendBeacon: deny },
  });
  const start = () => {
    for (const [, script] of html.matchAll(/<script src="([^"]+)"/g)) {
      vm.runInContext(load(script), ctx);
      if (script === "feedback.js") {
        store = ctx.FeedbackDemo.create();
        ctx.FeedbackDemo = { create: () => store };
      }
    }
  };
  start();
  const { reason, preview, consent, save, erase } = elements;
  const select = value => { reason.value = value; reason.handlers.change(); };
  const setConsent = value => { consent.checked = value; consent.handlers.change(); };
  const clickSave = () => save.handlers.click();
  const eraseAll = () => erase.handlers.click();
  select("known_service");
  const disclosed = preview.textContent;
  assert.equal(disclosed, '{"fixture":"synthetic-v22","reason":"known_service"}');
  setConsent(true);
  setConsent(false);
  assert.ok(save.disabled);
  clickSave();
  assert.equal(store.read(), undefined);
  setConsent(true);
  clickSave();
  assert.equal(store.read(), disclosed);
  assert.equal(preview.textContent, "");
  eraseAll();
  assert.equal(store.read(), undefined);
  assert.equal(consent.checked, false);
  select("other");
  setConsent(true);
  eraseAll();
  clickSave();
  assert.equal(store.read(), undefined);
  assert.equal(preview.textContent, "");
  select("https://synthetic.invalid/path?secret=fixture#fragment");
  assert.equal(preview.textContent, "");
  assert.equal(consent.disabled, true);
  select("expected_site");
  setConsent(true);
  clickSave();
  now = ttl - 1;
  tick();
  assert.ok(store.read());
  now = ttl;
  tick();
  assert.equal(store.read(), undefined);
  assert.ok(save.disabled);
  select("expected_site");
  setConsent(true);
  clickSave();
  handlers.pagehide();
  assert.equal(store.read(), undefined);
  start();
  assert.equal(store.read(), undefined);
});
