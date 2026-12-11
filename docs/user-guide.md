# User guide

LungScope shows a forward uncertainty study of a reduced lung model in the
browser: the airway tree in 3D, colored by an input or a result, and every
sample's run at an element you click. The [README](../README.md) covers the
installation.

![LungScope with the 4-generation study and the popup of a terminal unit](images/viewer.png)

*The 4-generation study at t = 0.50 s, colored by the expansion V/V₀ of sample
3, which also sizes the terminal units' spheres. The popup shows the 12 runs of
terminal unit 15 with their quantile band, sample 3 in orange, and a histogram
of the runs' values at that time.*

## Starting

```sh
uv run --locked lungscope --study output/random_field/study.json
```

`--study` takes the `study.json` that the supplied QUEENS script `run_uq.py`
writes into its output folder. LungScope reads every sample with the status
`complete`: its input mesh, its 4C result series and its random-field
coefficients. It stops with an error if the samples differ in geometry or output
times. Then trame prints the page's address, by default `http://localhost:8080/`,
and opens it in the browser.

| Option | |
| --- | --- |
| `--study PATH` | a forward-UQ study (`study.json`) |
| `--mesh PATH` | a single lung model (`.vtu` with line elements) instead: its input arrays, without time or samples |
| `--lobes DIR` | draw the lung from CT lobe masks (see [Large trees and CT lobes](#large-trees-and-ct-lobes)) |
| `-p N`, `--port N` | serve on port N instead of 8080 |
| `--server` | open no browser; open the printed address yourself |

Without `--study` and `--mesh`, `lungscope` shows a starter scene, a generated
cone, to check the setup. The server stops by itself when no page has been
connected for 5 minutes (trame's `--timeout`, in seconds; 0 keeps it running).

## The window

- **Top bar**: the study's folder and its number of samples, and two switches
  that hide the **Terminal units** and the **Lung**.
- **Side panel**: what the 3D view is colored by (**Color by**). A study whose
  inputs differ between the samples also gets an **Input/Output** switch above
  it (see [The Input/Output mode](#the-inputoutput-mode)).
- **3D view**: the airway tree, its terminal units and a translucent lung around
  them, with the **legend** in the bottom left corner and, after a click on an
  element, the **popup** in the top right corner.
- **Time bar** at the bottom: the output time step, playback, and the sample of
  the "One sample" colorings.

## The 3D view

Drag to rotate, scroll to zoom, and drag with the middle mouse button to pan.
The toolbar at the top resets the camera, looks along an axis, and switches
between rendering in the browser (the default) and rendering on the server
("Toggle rendering mode"), which can help a browser without a fast graphics card.

A click on an airway or a terminal unit, without dragging, opens its popup.
Elements for which the coloring has no value are gray, e.g. the airways for the
expansion, which only terminal units have.

Each terminal unit is a sphere that hangs on the tip of its airway. Its size
follows the unit's expansion V/V₀ at the time step shown, so the spheres grow
and shrink as the lung breathes. The smallest size stands for the 1st
percentile of the expansion over all samples and time steps, the largest for
the 99th, and values beyond take the end sizes, so a size means the same
expansion at every step and in every sample. With a "One sample" coloring the
sizes follow that sample's expansion, otherwise the mean over the samples.
Without an expansion, as for a single model (`--mesh`), all spheres have one
size.

## Color by

The choices come in four groups:

- **Constant over time**: a solid color, and the model's input arrays that are
  the same in every sample, such as `generation` (the default), `radius`, `v0`
  (the reference volume) or `block_id` (airway or terminal unit). An integer
  array that spans at most 8 values gets one color per value.
- **Changing over time**: means over the samples: **pressure (mean)**,
  **pressure differential (mean)** (p_1 − p_2 across each airway) and
  **expansion (mean)**, a terminal unit's volume over its reference volume,
  V/V₀, which is 1 at the reference volume.
- **One sample, changing over time**: the same quantities in one sample, e.g.
  **expansion (sample)**. The time bar then shows ◀ sample 3 ▶ to step through
  the samples. All samples of a choice share one whole color range: with the
  dynamic range off (see [The legend](#the-legend)), a color means the same
  value in every sample.
- **Uncertain and changing over time**: the standard deviation over the samples
  (ddof = 1), **pressure (std)** and **expansion (std)**, from light (the
  samples agree) to dark orange (they differ).

Along an airway the pressure's color runs from its value at one end to its value
at the other; a terminal unit shows the pressure at its entrance. Values of both
signs, such as the pressure differential, get a blue-to-red colormap centered on
zero, on a logarithmic scale where their sizes span a factor of 100 or more (the
legend then says so). The colors of a quantity over time span its values
between the 1st and the 99th percentile, so that a few extreme elements do not
wash out the others; values beyond take the end colors.

## The time bar

The buttons play backward fast, play backward, stop, play and play fast (4 times
the speed). The slider picks the time step, shown as "t = 0.50 s · step 25 /
50". **Speed** sets the steps per second, from 1 to 20; where drawing a step
takes longer, playback skips steps to keep the pace. Playback stops at the last
step (backward: at the first); play again to start over.

With a "One sample" coloring, ◀ and ▶ beside "sample 3" pick the sample. The
time step and the value window stay.

## The legend

The legend names the coloring and shows its color bar; gray swatches mark the
elements "not defined for this element".

- The slider under the bar is the **value window**: only the elements whose
  values reach into it are drawn ("Shown: 1.05 to 1.1"), and hidden elements
  cannot be clicked. A new coloring opens the window to the whole range; another
  time step or sample keeps it.
- The switch in the top right corner is the **dynamic range**. On (the default),
  the colors span the values drawn now: those at the shown time step, within the
  value window. Off, they span the whole range of all time steps, so that a
  color means the same value at every step. While the bar spans less than the
  whole range, the line under the slider also names the whole range.
- The last row is the **sphere size**: whose expansion sizes the terminal
  units (the mean of the samples or one sample), and the expansion that the
  smallest and the largest sphere stand for. It shows while the terminal units
  do, also with a solid color.

## The popup

A click on an element opens a card with every run of the quantity the 3D view is
colored by, for a mean, a standard deviation or one sample alike; while the
coloring is constant over time, it shows the pressure. Its title names the
element ("Terminal unit 15", "Airway 7 · generation 3"), the line below it the
quantity and the number of runs. The popup follows the time step, the coloring
and the sample until × closes it.

- **Run chart**, on the left. The upper panel draws each run in gray, the band
  in blue and its line (the mean or the median) in bold blue. The lower panel
  draws each run minus that line, where a spread too small to see beside the
  values shows. A vertical line marks the time step; with a "One sample"
  coloring, that sample is drawn in orange. Drag in the chart to zoom, and
  double-click to zoom out.
- **Band**, the toggle in the top right corner. **min–max** is the range from
  the lowest to the highest run, around the mean; the hover label names the
  runs at its edges. **quantiles** are the 5–95 % and 25–75 % ranges around the
  median, the inner one darker. Another band keeps the chart's zoom.
- **Readout**, under the chart: the values at the time step. First the shown
  sample's value, then the line, for min–max the standard deviation, and the
  ranges.
- **Histogram**, on the right: the runs' values at the time step, counted in
  bins (5 for 12 runs) on a value axis of its own. A tick on the left marks each
  run (hover: which one); the band's ranges and line lie behind the bars, and
  the shown sample is orange.

## The Input/Output mode

For a study whose inputs differ between the samples, such as a random elasticity
field, the switch at the top of the side panel changes between the **Output**
mode, everything above, and the **Input** mode, which shows the model's inputs,
one sample at a time:

- The side panel lists the **Inputs** that differ between the samples and on
  which elements they are defined, e.g. `elasticity_e` on the terminal units.
  A line under the list says where the shown input's values come from.
- A random field that can be rebuilt from the samples' coefficients ξ is shown
  rebuilt: log(E/E₀) = F ξ, with F the Cholesky factor of the prior's covariance
  or the modes in the study's KLE modes file, and E = E₀ exp(F ξ). The field
  itself is listed as an input too, **random field log(E/E₀)**. The line under
  the list tells how closely the rebuilt elasticity matches the sample files'
  (3e-16 for the 4-generation study).
- The bottom panel takes the place of the time bar. Its table lists the mean and
  the standard deviation over the samples, then every sample, each with the
  min, max and mean over the elements and the std of its values. Its chart shows
  each sample's range over the elements, mean ± std darker inside it, and the
  mean as a dot. Click a row, or click or drag across the chart, to show that
  sample in the 3D view (or the mean, or the std); the arrow keys step through
  the samples while the chart has the focus.
- A click on an element opens a popup with its value in every sample, their mean
  and a band of one standard deviation around it.
- The terminal units' spheres show the expansion of the picked sample (for the
  mean and std rows, of the mean) at the time step that the output mode shows,
  as the legend's last row says.
- Picking a sample here also picks it for the "One sample" colorings, and the
  other way round. Each mode has its own dynamic range, which starts off in the
  input mode, so that the colors span all samples. The output mode keeps its
  coloring and time step; playback stops on the way to the input mode.

## Large trees and CT lobes

A tree of more than 2,000 elements, such as a 16-generation lung of about
90,000, is drawn as an overview: the 1,024 thickest airways as tubes and the
other airways as lines, as the legend notes. The terminal units stay spheres. A
click picks lines and spheres within a few pixels. When the server renders the
view, it draws the spheres of a tree with more than 2,000 terminal units
coarser, which keeps that fast on a server that renders without a graphics
card.

Without `--lobes`, the lung around the tree is an illustrative shape fitted
around it. `--lobes DIR` draws it from CT lobe masks: the folder holds
`lobe_*.nii.gz` and a `lobes.json` whose `mesh_from_world`, a 4 × 4 matrix,
places them on the mesh. For masks without that file,

```sh
uv run --locked lungscope-fit-lobes DIR --mesh lung.vtu
```

fits an affine transform that puts the model's terminal units into the lobes,
writes it to `DIR/lobes.json` (`--force` replaces an existing one) and prints
the share of units that end up inside a lobe. For the 16-generation lung, about
30,000 terminal units, this takes about 4 minutes.
