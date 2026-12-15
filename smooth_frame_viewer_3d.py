"""
APS Terminal Ballistics Lab V8.9 - Smooth Plate Surface 3D Frame Viewer Studio
=============================================================================
Dedicated 3D frame inspector with Screen-Space Surface Reconstruction (Bilateral
Depth & Color Filtering + 3D Normal Reconstruction + SSAO + Temporal Sub-Frame
Interpolation) so MPM particles fuse into a smooth, solid metallic armor plate.
"""

import tkinter as tk
from frame_viewer_3d import FrameViewer3DApp


class SmoothFrameViewer3DApp(FrameViewer3DApp):
    """
    Smooth Plate Surface 3D Frame Viewer with all capabilities of FrameViewer3DApp
    (cross-section slicing, 6 colormaps, material filters, camera orbit/pan/zoom,
    and animated GIF export) plus Screen-Space Surface Reconstruction and 2x
    temporal sub-frame interpolation enabled by default.
    """
    def __init__(self, root):
        super().__init__(root, smooth_surface_default=True)


def main():
    root = tk.Tk()
    app = SmoothFrameViewer3DApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()

