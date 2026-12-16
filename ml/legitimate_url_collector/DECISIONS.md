# Decisions

## Independent lineage

LUC starts from the develop line as a standalone project. Experimental V21.4.1 references `eba5cb6` and `fddf2c4` are historical context only. Do not merge them. The reported 195-test baseline belongs to that earlier work and was neither inspected nor rerun here.

## One package directory

Mapping the package name to the project root lets Python discover it directly from `ml`. Setuptools packages only the named module tree. Both entry points call the same function. The runtime has no third-party dependencies.

## Admission boundary

Reuse shared PhishGuard admission through a narrow optional adapter when available. Assume no experimental V21 implementation in develop. Keep private reference data outside Git and the collector. Without verified evidence, admission stays closed.
