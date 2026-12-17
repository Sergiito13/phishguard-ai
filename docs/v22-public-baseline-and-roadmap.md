# V22: baseline and review gates

These notes describe proposed controls for future work, not a production or model change. Keep the existing detector and thresholds as the baseline. A development holdout already examined during experimentation is not an independent test.

| Workstream | Review gate |
| --- | --- |
| Data admission | Establish rights for the intended use and exact, dated provenance before processing. Record all exclusions and admit no observation from publication metadata alone. |
| Independent evaluation | Freeze operator, domain, lineage and temporal separation, denominators, metrics and uncertainty before scoring. A synthetic fixture is not evaluation evidence. |
| Defensive validation | Test inert inputs and simulated service failures offline; report browser and real-service checks separately. An unavailable analysis does not imply a verdict. |
| Voluntary feedback | Preview the exact fields, require unselected opt-in, minimize inputs and allow deletion. A local demo does not authorize collection or model updates. |

Release readiness requires independent, representative evidence and separate authorization. No training, deployment, collection, or release is proposed by this documentation change.
