"""Keep the GUI window at full screen size. Xvnc has no window manager to do it.

Runs on the Euler node next to the GUI. Resizes the first big top-level window.
"""

import time

from Xlib import display

MAPPED = 2  # X11 map_state "viewable"

connection = display.Display()
root = connection.screen().root
main_window = None
while True:
    # Read the size every time: the viewer resizes the desktop to its window.
    root_geometry = root.get_geometry()
    width, height = root_geometry.width, root_geometry.height
    if main_window is None:
        for window in root.query_tree().children:
            try:
                if (
                    window.get_attributes().map_state == MAPPED
                    and window.get_geometry().width >= 800
                ):
                    main_window = window
                    break
            except Exception:
                pass
    if main_window is not None:
        try:
            geometry = main_window.get_geometry()
            full_screen = (0, 0, width, height)
            if (geometry.x, geometry.y, geometry.width, geometry.height) != full_screen:
                main_window.configure(x=0, y=0, width=width, height=height)
                connection.sync()
        except Exception:
            main_window = None  # window closed; look for a new one
    time.sleep(1)
