"""Scene updates that the browser applies one at a time, in the order the server sent them.

The scene renders in the browser: after every change (``LungScene.update_view``), trame-vtk 2.11
publishes the scene's changes, and the browser's view (``vtk-sync-view``) applies each of them
with ``updateViewState`` as soon as it arrives. An update names its arrays by hash; the browser
fetches those it has not cached from the server and applies each actor's arrays once they are
all there. Nothing waits for the update before: while one update still waits for its arrays,
the next is applied already. If the next one's arrays are cached (a time step the browser has
seen), they go on at once, and the earlier update's arrays, when they arrive, replace them. So
after fast playback through steps the browser had not seen, the last step can be drawn with an
earlier step's values on some actors and its own on others, until the next update.

``UpdatesInOrder``, put into the scene's view, makes the browser's view apply an update only
once the one before it is applied and drawn (``serve/update_order.js``). It gets the view as
trame-vtk's own parts inside a view get it, as what the view provides under the name "view".
An update that has not ended after 10 s holds up the next one no longer.
"""

from pathlib import Path

from trame_client.widgets.core import AbstractElement

SERVE = Path(__file__).with_name("serve")
COMPONENT = "lungscope-updates-in-order"  # the Vue component that the script registers
MODULE = {  # for server.enable_module: the script and the Vue plugin that registers the component
    "serve": {"__lungscope": str(SERVE)},
    "scripts": ["__lungscope/update_order.js"],
    "vue_use": ["lungscope_update_order"],
}


class UpdatesInOrder(AbstractElement):
    """Inside a trame-vtk view in the page: makes the browser apply its updates one at a time.

    Put it into the view (``with view: UpdatesInOrder()``); the view passes it on to its
    ``vtk-sync-view``, which provides itself to what it holds. It draws nothing.
    """

    def __init__(self, **kwargs):
        super().__init__(COMPONENT, **kwargs)
        if self.server:
            self.server.enable_module(MODULE)
