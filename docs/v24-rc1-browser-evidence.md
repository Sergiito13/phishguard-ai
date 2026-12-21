# V24 RC1: browser runtime evidence

- Web checkout: e9f1acc76a94f461818a012d579771c7d1f3b82c.
- Extension checkout: 18b7c0e (PRIV-004), unmodified. WXT 0.21.5 and Vite 8.3.8 built Chrome MV3 and Firefox MV2.
- Browser profiles were temporary and isolated; all tested HTTP requests went to loopback fixtures, without model or corpus access.

| Client | Runtime | Verified |
| --- | --- | --- |
| Web | Chrome 159.0.8154.108 | 6/6: both 200 labels, 422/500/503 with no verdict, subsequent 200 recovery |
| Web | Edge 159.0.4402.72 | Same 6/6 |
| Unpacked MV3 extension | Edge 159.0.4402.72 | 5 verified envelopes: both 200 labels, 422 invalid-input error, 500 server error, 503 model unavailable. Errors showed no verdict. 503-to-200 recovery is not verified for the extension. |
| MV2 extension | Firefox 162.0.1 installed | Build and BVR-003 runner self-test passed. No Firefox runtime cases were run. |

Web checks exercised the form and rendered report in Chromium browser
engines. The uncalibrated score was displayed on a scale of 0 to 1, the
unflagged result was not a safety guarantee, and the warning showed safe
advice. For the extension, the running service worker was identified
from its own manifest and the actual action popup opened using
`chrome.action.openPopup()`. No `popup.html` stand-in was used. This
was a functional smoke with a loopback tab, not a permission or privacy
audit or the full Browser Validation protocol.

For a Firefox runtime result, use the existing BVR-003 assisted session
on a temporary Firefox profile with the built MV2 manifest: load it as
a temporary add-on via `about:debugging`, then use the real toolbar
popup on the local fixtures. Treat a preflight or a build as neither a
runtime result nor evidence of recovery. No push, merge, or deployment.

## Firefox automation follow-up (2026-12-21)

Re-ran the BVR-003 runner self-test against the exact extension source
`18b7c0ee5725b91edd539c287a975f37fb5d1c3a`. It passed matrix and evidence
classification checks only. The official Firefox 162.0.1 Linux binary
reported its version, but launching headless with fresh laboratory profiles
stopped before opening a page (`Could not find profile folder`). This
cloud environment has no supported desktop control for Firefox's native
extension toolbar. Mozilla's temporary installation tooling does not by
itself prove the popup interaction. No browser security settings were
changed and no personal profile was used.

**Pending:** temporary add-on installation in a running Firefox instance,
the real toolbar popup, and all 13 BVR-003 runtime cases (including error
handling and recovery). The local `browser-results.json` attempt records
`INCOMPLETE`, zero observed cases, and no fabricated manifest digest or
request counts. It is not a successful BVR-003 run. No raw evidence is
committed. The candidate's test and documentation changes can integrate
into `develop` independently of this pending browser gate; this does not
authorize deployment or a change to any model or dataset.

Edge's subsequent toolbar recovery check did pass; see
[Edge recovery evidence](v24-rc-edge-recovery.md).
