"""The legend of the scene's coloring: a horizontal color bar with ticks, bottom left.

Below the bar, a slider chooses the value window: only the elements whose values reach into it
are drawn, and the parts of the bar outside it are shaded. A switch in the top right corner turns
the dynamic range on or off: with it the colors span the values drawn now, those of the shown time
step (in the input mode: sample) within the window (see ``LungScene.set_dynamic``), and so do the
bar and its ticks; the slider keeps the whole range, which the line below it names then. At the
bottom, the sizes of the terminal units' spheres: the expansion their smallest and largest stand for.
"""

from trame.widgets import html
from trame.widgets import vuetify3 as v3

INK = "#52514e"
MUTED = "#898781"
SHADE = "rgba(255, 255, 255, 0.8)"  # over the parts of the bar outside the value window
DYNAMIC_TIP = (
    "Dynamic range: the colors span the values shown now, at this time step. "
    "Off: they span the whole range, the same at every time step."
)
SAMPLE_DYNAMIC_TIP = (  # for an input in the input mode (the legend's over_samples)
    "Dynamic range: the colors span the values shown now, in this sample. "
    "Off: they span the values of all samples, the same in every sample."
)
TIP = f"(legend.over_samples ? '{SAMPLE_DYNAMIC_TIP}' : '{DYNAMIC_TIP}')"
LARGE_DOT = 16  # pixels: the largest sphere in the legend; the smallest is legend.size.ratio of it

# where the value window's ends are on the bar, in % of its width (a block per value: its edges)
_SPAN = "(legend.range.max - legend.range.min)"
WINDOW_LEFT = (
    "(legend.classes.length ? 100 * value_window[0] / legend.classes.length "
    f": 100 * (value_window[0] - legend.range.min) / {_SPAN})"
)
WINDOW_RIGHT = (
    "(legend.classes.length ? 100 * (value_window[1] + 1) / legend.classes.length "
    f": 100 * (value_window[1] - legend.range.min) / {_SPAN})"
)
NARROWED = "(value_window[0] > legend.range.min || value_window[1] < legend.range.max)"
# the slider spans the bar; for a block per value, from the middle of the first to that of the last
SLIDER_STYLE = "{ marginInline: legend.classes.length ? (50 / legend.classes.length) + '%' : '0px', marginTop: '-2px' }"


def _number(value: str) -> str:
    """A position on the slider as the value it stands for, shown with 4 significant digits; on a
    log scale (``legend.log_from``) the slider's units are those of ``coloring.scaled``."""
    value = f"(legend.log_from ? Math.sign({value}) * legend.log_from * (10 ** Math.abs({value}) - 1) : {value})"
    return f"(+Number({value}).toPrecision(4))"


def _label(end: int) -> str:
    """The value at one end of the value window, as the page shows it."""
    return f"(legend.classes.length ? legend.classes[value_window[{end}]] : {_number(f'value_window[{end}]')})"


# the line below the slider: what the window shows, and on a zoomed bar the slider's whole range
WINDOW_TEXT = (
    f"({NARROWED} ? 'Shown: ' + {_label(0)} + ' to ' + {_label(1)} + (legend.zoomed ? ' of ' : '') "
    ": 'All elements shown' + (legend.zoomed ? ': ' : '')) "
    f"+ (legend.zoomed ? {_number('legend.range.min')} + ' to ' + {_number('legend.range.max')} : '')"
)


def add_legend() -> None:
    """The legend in state variable ``legend`` (from ``LungScene.show``); hidden while it is None.

    A gradient or one block per value, with ticks, and a swatch for each listed item, such as
    the gray of elements for which the coloring is not defined; below them the legend's ``note``,
    if it has one, such as what the overview of a large tree draws as lines.

    Where the legend has a ``range``, a slider sets ``value_window`` ([first, last] in it, see
    ``LungScene.set_window``), and the switch ``dynamic_range`` is on where the legend allows it
    (``dynamic``). A ``zoomed`` bar spans the dynamic range, not the slider's.

    Where the terminal units' sizes follow their expansion (``size``: title, the ``small`` and
    ``large`` value, and the smallest size's ``ratio`` to the largest), a small and a large dot
    stand for them while the units are shown (state ``show_units``). A legend without a
    ``title`` has no colors to explain (the solid color) and shows the sizes alone.
    """
    tick_style = (
        "{ position: 'absolute', left: tick.pos + '%', top: 0, "
        "transform: 'translateX(-50%)', textAlign: 'center', whiteSpace: 'nowrap' }"
    )
    swatch_style = (
        "{ background: item.color, width: '12px', height: '12px', "
        "borderRadius: '2px', marginRight: '8px', display: 'inline-block' }"
    )
    shade = f"position: 'absolute', top: '-1px', bottom: '-1px', background: '{SHADE}'"
    window_shown = "legend.range && value_window"
    sizes_shown = "legend.size && show_units"
    with v3.VCard(
        v_if=f"legend && (legend.title || ({sizes_shown}))",
        classes="px-5 pt-3 pb-2",
        elevation=2,
        style="position: absolute; bottom: 20px; left: 20px; z-index: 1; width: 300px",
    ):
        with html.Div(
            v_if="legend.range",
            style="position: absolute; top: 2px; right: 6px",
            raw_attrs=[f':aria-label="{TIP}"'],
        ):
            v3.VSwitch(
                v_model=("dynamic_range",),
                disabled=("!legend.dynamic",),
                color="primary",
                density="compact",
                hide_details=True,
                inset=True,
            )
            v3.VTooltip(activator="parent", text=(TIP,), location="top", max_width=260)
        html.Div(
            "{{ legend.title }}",
            v_if="legend.title",
            classes="text-subtitle-2 text-center mb-1",
            style=("legend.range ? 'padding: 0 40px' : ''",),
        )
        with html.Div(v_if="legend.title", style="position: relative"):
            html.Div(
                v_if="legend.gradient",
                style=("{ background: legend.gradient, height: '12px', borderRadius: '2px' }",),
            )
            with html.Div(v_if="legend.steps.length", style="display: flex; gap: 2px; height: 12px"):
                html.Div(
                    v_for="(step, k) in legend.steps",
                    key="k",
                    style=("{ background: step.color, flex: 1, borderRadius: '2px' }",),
                )
            with html.Template(v_if=f"{window_shown} && !legend.zoomed"):
                html.Div(style=(f"{{ {shade}, left: '-1px', width: 'calc(' + {WINDOW_LEFT} + '% + 1px)' }}",))
                html.Div(style=(f"{{ {shade}, right: '-1px', width: 'calc(' + (100 - {WINDOW_RIGHT}) + '% + 1px)' }}",))
        with (
            html.Div(v_if="legend.title", style="position: relative; height: 22px", classes="text-caption"),
            html.Div(v_for="(tick, k) in legend.ticks", key="k", style=(tick_style,)),
        ):
            html.Div(style=f"width: 1px; height: 4px; background: {INK}; margin: 0 auto")
            html.Div("{{ tick.label }}", style="line-height: 16px")
        with html.Template(v_if=window_shown):
            v3.VRangeSlider(
                v_model=("value_window",),
                min=("legend.range.min",),
                max=("legend.range.max",),
                step=("legend.range.step",),
                color="primary",
                density="compact",
                hide_details=True,
                thumb_size=14,
                track_size=3,
                style=(SLIDER_STYLE,),
                raw_attrs=['aria-label="Value window: only the elements whose values reach into it are shown"'],
            )
            html.Div(f"{{{{ {WINDOW_TEXT} }}}}", classes="text-caption", style=f"color: {MUTED}; line-height: 16px")
        with html.Div(
            v_for="item in legend.items",
            key="item.label",
            classes="d-flex align-center text-caption",
            style=(f"{window_shown} && {NARROWED} ? 'opacity: 0.5' : ''",),
        ):
            html.Span(style=(swatch_style,))
            html.Span(f"{{{{ item.label }}}}{{{{ {window_shown} && {NARROWED} ? ' (hidden)' : '' }}}}")
        with html.Div(v_if=sizes_shown, classes="text-caption", style=("legend.title ? 'margin-top: 6px' : ''",)):
            html.Div("{{ legend.size.title }}", classes="text-center", style="line-height: 16px")
            with html.Div(classes="d-flex align-center justify-center", style=f"height: {LARGE_DOT + 4}px"):
                html.Span(style=(_dot(f"{LARGE_DOT} * legend.size.ratio"),))
                html.Span("{{ legend.size.small }}", classes="ml-2 mr-6")
                html.Span(style=(_dot(str(LARGE_DOT)),))
                html.Span("{{ legend.size.large }}", classes="ml-2")
        html.Div("{{ legend.note }}", v_if="legend.note", classes="text-caption mt-1", style=f"color: {MUTED}")


def _dot(size: str) -> str:
    """The style of a round dot ``size`` pixels wide (a JavaScript expression), for the sphere sizes."""
    return (
        f"{{ display: 'inline-block', width: ({size}) + 'px', height: ({size}) + 'px', "
        f"borderRadius: '50%', background: '{MUTED}' }}"
    )
