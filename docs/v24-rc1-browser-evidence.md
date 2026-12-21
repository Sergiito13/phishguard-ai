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
