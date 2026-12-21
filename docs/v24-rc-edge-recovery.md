# V24 RC: Edge extension recovery after HTTP 503

Base: monorepo `750653705540fb93dbb8e02da360125c648b3f32`.
Extension tested: `18b7c0ee5725b91edd539c287a975f37fb5d1c3a` (0.1.0,
unmodified); Chrome MV3 build in Microsoft Edge 159.0.4402.72 on Windows.

## Fixture and result

A temporary isolated Edge profile loaded the extension unpacked. The
extension service worker's own manifest identified PhishGuard AI. The
test opened the actual action popup with `chrome.action.openPopup()`;
it did not navigate a regular tab to popup.html.

1. With an active test page at `http://127.0.0.1:8000/`, click **Analizar
   URL**. The loopback `POST /api/v1/analyze` answered 503 with
   `Retry-After: 20` and an inert JSON error. Exactly one analysis
   request reached the fixture. The popup reported temporary model
   unavailability and showed no classification or score.
2. Wait 22,509 ms of real elapsed time. Do not patch browser clocks,
   storage, the breaker or production code. Close the popup, navigate
   the same isolated profile to `http://127.0.0.1:8000/recovery-fixture`
   and reopen the same toolbar action. Both pages deliberately have the
   same normalized origin. No successful response was previously cached.
3. Next manual analysis received the fixture 200 response:
   `not_flagged`, score 0.42, threshold 0.5, 20 features, uncalibrated,
   fake model version `synthetic-rc`, and the URL echoed from the
   analysis request. Exactly two analysis requests in total reached the
   fixture. The popup showed **Sin indicios detectados** with its
   experimental disclaimer, and no stale error. The fixture and browser
   process exited afterward.

This closes the earlier pending Edge recovery smoke in
`v24-rc1-browser-evidence.md` for the same-profile, reopened popup
workflow. Continuous-open popup recovery was not established; this run
does not measure timeout, production model performance or Firefox behavior.
No external URL, remote API, real model or evaluation data was used.
