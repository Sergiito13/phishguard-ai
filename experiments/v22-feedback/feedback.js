(function (root) {
  "use strict";
  const reasons = Object.freeze(["expected_site", "known_service", "other"]);
  const ttl = 60 * 1000;
  function create(clock = () => performance.now()) {
    let draft, saved, expires;
    function expire() {
      if (saved && clock() >= expires) saved = undefined;
    }
    function clear() { draft = saved = expires = undefined; }
    return Object.freeze({
      preview(reason) {
        draft = undefined;
        expire();
        if (saved) throw new Error("Report already saved");
        if (!reasons.includes(reason)) throw new TypeError("Unsupported reason");
        draft = JSON.stringify({ fixture: "synthetic-v22", reason });
        return draft;
      },
      confirm(consent) {
        expire();
        if (consent !== true || !draft || saved) throw new Error("Cannot save");
        expires = clock() + ttl;
        saved = draft;
        draft = undefined;
      },
      read() { expire(); return saved; },
      clear,
    });
  }
  root.FeedbackDemo = Object.freeze({ create, ttl });
})(globalThis);
