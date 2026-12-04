# lungscope

Interactive visualization of reduced lung simulations and uncertainty studies with 4C, QUEENS, and trame.

## Getting started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run
the following from the repository root.

```sh
uv sync --locked
uv run --locked lungscope
```

Open the local URL printed by trame. The starter scene uses a generated VTK
cone so it can run before any simulation files are available. Drag to rotate
the scene and scroll to zoom.

The project uses Python 3.12 for development. A standard Python environment
also works with `python -m pip install -e .` followed by `lungscope`.

## Viewing a study

A forward uncertainty study is the output folder of the supplied QUEENS script
`run_uq.py`: a `study.json` that lists the samples, and each sample's input mesh
and 4C result series. Open it with

```sh
uv run --locked lungscope --study output/random_field/study.json
```

| Option | |
| --- | --- |
| `--study PATH` | a study's `study.json` |
| `--mesh PATH` | a single lung model (`.vtu` with line elements) instead of a study |
| `--lobes DIR` | draw the lung from CT lobe masks (`lobe_*.nii.gz` and `lobes.json`) |
| `-p N`, `--port N` | serve on port N instead of 8080 |
| `--server` | open no browser |

`lungscope-fit-lobes DIR --mesh lung.vtu` writes the `lobes.json` that places
lobe masks on a lung model, for masks that come without one.

The [user guide](docs/user-guide.md) explains the views and controls. The
[developer guide](docs/developer-guide.md) explains the code's layers and how
to add quantities, uncertainty bands and linked views.

## Project

The goal is an extensible local browser application for inspecting reduced
lung studies. The first study connects a spatial random material field to
terminal-unit expansion, with spatial ensemble statistics and linked
time-series plots.

See the [project guide](docs/project-guide.md) for the code layout, data
requirements, and first implementation milestone.

## Software

- [4C-Multiphysics](https://www.4c-multiphysics.org/)
- [QUEENS](https://queens-py.github.io/queens/)
- [trame](https://kitware.github.io/trame/)
