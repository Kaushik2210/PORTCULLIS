# Contributing

Thanks for helping out. For anything bigger than a small fix, please open an issue first so we can agree on the approach.

## Setup

Python 3.13, [uv](https://docs.astral.sh/uv/) and optionally [just](https://github.com/casey/just).

```sh
uv sync
```

## Before you open a pull request

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy packages tests
uv run pytest -q -m "not slow and not needs_infra and not needs_model"
```

`just check` also runs the latency guards. For `apps/dashboard`, run `npm ci`, `npx tsc --noEmit`, `npm run lint`, `npm test` and `npm run build`.

## Pull requests

- Keep each pull request to one change.
- Add or update tests when behaviour changes.
- Say what you changed, why, and how you checked it.

Contributions are accepted under the project's [license](LICENSE).
