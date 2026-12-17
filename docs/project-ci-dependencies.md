# Project CI dependency lock

Project CI runs for every PR to `develop` and every push to `develop`. The two-job gate does not disappear for docs-only updates. Its Python job targets Ubuntu x64 with Python 3.12.14 and wheels only. The CI input intentionally uses FastAPI's core and the HTTP test client, not the production server, cloud or CLI extras. Python CI dependencies are not production dependencies. LUC's existing cross-platform workflow is unchanged; project CI runs the LUC CLI smoke test on PRs and its offline unit suite after integration.

Update the exact direct versions in `.github/workflows/project-ci-python.in` when needed. From the repository root, using uv **0.9.18** and the target Python version:

```sh
uv pip compile --no-config --python-version 3.12.14 --python-platform x86_64-manylinux_2_28 --only-binary ':all:' --generate-hashes --default-index https://pypi.org/simple .github/workflows/project-ci-python.in --output-file .github/workflows/project-ci-python.lock
```

Review changes to exact versions and public wheel hashes. On the chosen Linux runner install with pip `--require-hashes --only-binary=:all:`, run `python -m pip check`, then both regression jobs. Separately, the frontend uses its checked-in npm lock with `npm ci`. Do not add credentials, private package indexes, model artifacts or data to these jobs.
