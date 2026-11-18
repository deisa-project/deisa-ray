# deisa-ray: Dask-on-Ray Enabled In Situ Analytics

deisa-ray connects an iterative, distributed simulation to Python analytics
running alongside it. Simulation ranks publish chunks through a `Bridge`;
analytics callbacks receive the assembled arrays as tagged Dask arrays and run
on a Ray cluster.

- **Simulation API:** `deisa.ray.Bridge` (`send`, `close`, `get`)
- **Analytics API:** `deisa.ray.Deisa` (`register`, `execute_callbacks`, `set`)
- **PCA helpers:** `deisa.ray.MergeablePCA` and the mergeable PCA primitives

## Documentation

- `docs/source/quick_start.rst` — end-to-end setup and first example
- `docs/source/API.rst` — user-facing API reference
- `docs/source/analytics.rst` — window, `when`, feedback, and I/O patterns
- `docs/source/tips.rst` — deployment tips
- `example/getting-started/` — runnable MPI + Ray example

Build the Sphinx docs from `docs/` with `make html`.

> **Note:** do not install or use `dask.distributed` alongside deisa-ray.
> deisa-ray provides its own Dask-on-Ray scheduler and the two are not
> compatible.

## Development

```bash
pip install -e ".[example]"   # runtime plus example extras
pytest .                      # test suite
poe format                    # ruff format + import sorting
poe typecheck                 # pyright
```
