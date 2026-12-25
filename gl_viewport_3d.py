"""
APS Terminal Ballistics Lab V9.0 - Hardware-Accelerated GPU OpenGL 3D Viewport
==============================================================================
Renders 3D MPM simulation frames (50k to 3M+ particles) directly on the NVIDIA
GPU via OpenGL 3.3 Core shaders & VBOs at 60-144 FPS with:
  - Spherical point-sprite PBR metallic shading & depth testing
  - Zero-copy GPU-side X/Y/Z cross-section slicing (instant slider dragging)
  - Material, Velocity, Damage, Temperature & Pressure colormaps + thermal glow
  - Interactive 3D Orbit / Pan / Zoom + Follow Shell & Follow Armor tracking
  - Domain bounding wireframe box, floor grid, and RGB axis triad
"""

from collections import OrderedDict
import ctypes
import math
import time
import numpy as np

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPainter, QSurfaceFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget

try:
    from OpenGL import GL
    _OPENGL_IMPORT_OK = True
except Exception:
    GL = None
    _OPENGL_IMPORT_OK = False


from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.7.0"

# ---------------------------------------------------------------------------
# Material RGB Palette (matches V8.24 material_models_3d IDs 0..24)
# ---------------------------------------------------------------------------
MAT_RGB_LUT = np.array([
    [130, 148, 168],  # 0: RHA Steel
    [72,  82,  96],   # 1: Tungsten (WHA)
    [195, 206, 218],  # 2: Aluminum 6061
    [235, 92,  48],   # 3: Explosive (HE/ERA)
    [118, 126, 136],  # 4: Soft Steel
    [224, 138, 62],   # 5: Copper Liner
    [245, 208, 66],   # 6: Fuze Brass
    [82,  106, 78],   # 7: Depleted Uranium (DU)
    [226, 218, 194],  # 8: Ceramic (SiC / Al2O3)
    [98,  112, 132],  # 9: Projectile Steel
    [54,  58,  64],   # 10: NERA Rubber
    [164, 174, 186],  # 11: Titanium Ti-6Al-4V
    [154, 174, 198],  # 12: FHA Steel
    [60,  66,  78],   # 13: Tungsten Carbide (WC)
    [192, 176, 118],  # 14: Kevlar Aramid
    [178, 188, 198],  # 15: Aluminum Foam
    [186, 144, 82],   # 16: Soviet STEF Textolite
    [116, 134, 152],  # 17: Cast Homogeneous Armor (CHA)
    [168, 188, 212],  # 18: High-Hardness Steel (HHS)
    [168, 166, 158],  # 19: Reinforced Concrete (40 MPa)
    [245, 199,  51],  # 20: Pure 24k Solid Gold (Au)
    [209, 184, 128],  # 21: Silica Sand / Sandbag
    [ 46, 158, 235],  # 22: Liquid Water (Cavitation Fluid)
    [148, 112,  69],  # 23: Woven Burlap / Canvas Fabric
    [235, 173,  71],  # 24: Ballistic Gelatin (10% Ordnance Gel)
    [125, 211, 252],  # 25: Bulletproof Glass (Laminated)
    [ 87,  99, 117],  # 26: Pure Lead (Pb)
    [240, 232, 214],  # 27: Cortical Bone
    [148,  99,  56],  # 28: Oak Hardwood Timber
    [194, 232, 252],  # 29: Crystalline Ice (H2O)
], dtype=np.uint8)


# ---------------------------------------------------------------------------
# OpenGL 3.3 Core GLSL Shaders
# ---------------------------------------------------------------------------
PARTICLE_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;
layout(location = 2) in float aScale;

uniform mat4 uMVP;
uniform mat4 uMV;
uniform float uPointScale;
uniform vec3 uSliceMin;
uniform vec3 uSliceMax;
uniform int uPass;

out vec3 vColor;
out float vClipped;

void main() {
    if (aPos.x < uSliceMin.x || aPos.x > uSliceMax.x ||
        aPos.y < uSliceMin.y || aPos.y > uSliceMax.y ||
        aPos.z < uSliceMin.z || aPos.z > uSliceMax.z ||
        abs(aScale) <= 0.01) {
        vClipped = 1.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        return;
    }
    if ((uPass == 0 && aScale <= 0.0) || (uPass == 1 && aScale >= 0.0)) {
        vClipped = 1.0;
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        return;
    }
    vClipped = 0.0;
    vColor = aColor;
    vec4 eyePos = uMV * vec4(aPos, 1.0);
    float dist = max(0.15, -eyePos.z);
    gl_Position = uMVP * vec4(aPos, 1.0);
    gl_PointSize = clamp((uPointScale * abs(aScale)) / dist, 1.5, 26.0);
}
"""

PARTICLE_FRAG_SRC = """
#version 330 core
in vec3 vColor;
in float vClipped;
uniform float uAlpha;

out vec4 FragColor;

void main() {
    if (vClipped > 0.5) discard;
    vec2 uv = gl_PointCoord * 2.0 - 1.0;
    float r2 = dot(uv, uv);
    if (r2 > 1.0) discard;

    float z = sqrt(max(0.0, 1.0 - r2));
    vec3 N = normalize(vec3(uv.x, -uv.y, z));

    // Studio 3-point metallic lighting in view space
    vec3 L1 = normalize(vec3(0.45, 0.72, 0.53));
    vec3 L2 = normalize(vec3(-0.65, -0.20, 0.73));
    vec3 V  = vec3(0.0, 0.0, 1.0);
    vec3 H  = normalize(L1 + V);

    float diff1 = max(dot(N, L1), 0.0);
    float diff2 = max(dot(N, L2), 0.0) * 0.28;
    float spec  = pow(max(dot(N, H), 0.0), 28.0) * 0.34;
    float rim   = pow(1.0 - max(dot(N, V), 0.0), 2.5) * 0.16;

    // Subtle edge ambient occlusion for depth readability
    float ao = mix(0.76, 1.0, z);
    vec3 col = vColor * (0.28 + 0.72 * diff1 + diff2) * ao + vec3(spec) + vec3(0.18, 0.28, 0.38) * rim;
    FragColor = vec4(clamp(col, 0.0, 1.0), uAlpha);
}
"""

LINE_VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aColor;

uniform mat4 uMVP;
out vec3 vColor;

void main() {
    vColor = aColor;
    gl_Position = uMVP * vec4(aPos, 1.0);
}
"""

LINE_FRAG_SRC = """
#version 330 core
in vec3 vColor;
out vec4 FragColor;

void main() {
    FragColor = vec4(vColor, 1.0);
}
"""


def _compile_shader(src: str, shader_type: int) -> int:
    sid = GL.glCreateShader(shader_type)
    GL.glShaderSource(sid, src)
    GL.glCompileShader(sid)
    ok = GL.glGetShaderiv(sid, GL.GL_COMPILE_STATUS)
    if not ok:
        log = GL.glGetShaderInfoLog(sid).decode("utf-8", errors="ignore")
        raise RuntimeError(f"GLSL compile error: {log}")
    return sid


def _link_program(vert_src: str, frag_src: str) -> int:
    vs = _compile_shader(vert_src, GL.GL_VERTEX_SHADER)
    fs = _compile_shader(frag_src, GL.GL_FRAGMENT_SHADER)
    prog = GL.glCreateProgram()
    GL.glAttachShader(prog, vs)
    GL.glAttachShader(prog, fs)
    GL.glLinkProgram(prog)
    ok = GL.glGetProgramiv(prog, GL.GL_LINK_STATUS)
    GL.glDeleteShader(vs)
    GL.glDeleteShader(fs)
    if not ok:
        log = GL.glGetProgramInfoLog(prog).decode("utf-8", errors="ignore")
        raise RuntimeError(f"GLSL link error: {log}")
    return prog


def _perspective(fov_deg: float, aspect: float, z_near: float, z_far: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(1e-4, aspect)
    m[1, 1] = f
    m[2, 2] = (z_far + z_near) / (z_near - z_far)
    m[2, 3] = (2.0 * z_far * z_near) / (z_near - z_far)
    m[3, 2] = -1.0
    return m


def _look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    fn = np.linalg.norm(f)
    f = f / fn if fn > 1e-8 else np.array([0.0, 0.0, -1.0], dtype=np.float32)
    s = np.cross(f, up)
    sn = np.linalg.norm(s)
    s = s / sn if sn > 1e-8 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def compute_particle_colors(pos, data_dict, mode="mat_id"):
    """Fast vectorized uint8 RGB computation for GPU upload."""
    n = len(pos)
    if n == 0:
        return np.zeros((0, 3), dtype=np.uint8)

    if mode == "velocity":
        vel = data_dict.get("velocity")
        if vel is None:
            vel = data_dict.get("vel")
        if vel is not None and len(vel) == n:
            spd = np.linalg.norm(vel, axis=1) if vel.ndim == 2 else np.abs(vel)
        else:
            spd = np.zeros(n, dtype=np.float32)
        # Dynamic upper range (400..1800 m/s) so both WWII (~750 m/s) and APFSDS (~1700 m/s) pop vividly
        vmax = float(np.percentile(spd, 99.5)) if n > 100 else float(np.max(spd) if n > 0 else 1000.0)
        vmax = max(350.0, min(1800.0, vmax * 1.15))
        t = np.clip(spd / vmax, 0.0, 1.0)
        # Crisp scientific Turbo-like ramp: deep slate-blue -> cyan -> emerald -> yellow -> crimson
        r = np.clip(28.0 + 227.0 * np.clip((t - 0.35) / 0.45, 0.0, 1.0), 0, 255)
        g = np.clip(46.0 + 209.0 * np.sin(np.clip(t * 1.12, 0.0, 1.0) * math.pi), 0, 255)
        b = np.clip(88.0 + 167.0 * np.sin(np.clip(t * 2.0, 0.0, 1.0) * math.pi) - 65.0 * np.clip((t - 0.45) / 0.55, 0.0, 1.0), 0, 255)
        return np.stack([r, g, b], axis=1).astype(np.uint8)

    if mode == "damage":
        dmg = data_dict.get("damage", np.zeros(n, dtype=np.float32))
        t = np.clip(dmg, 0.0, 1.0)
        r = np.clip(90.0 + 165.0 * t, 0, 255)
        g = np.clip(150.0 * (1.0 - 0.72 * t) + 70.0 * np.sin(t * math.pi), 0, 255)
        b = np.clip(175.0 * (1.0 - t), 0, 255)
        return np.stack([r, g, b], axis=1).astype(np.uint8)

    if mode == "temperature":
        tmp = data_dict.get("temperature", np.full(n, 298.0, dtype=np.float32))
        t = np.clip((tmp - 300.0) / 2600.0, 0.0, 1.0)
        r = np.clip(45.0 + 210.0 * np.power(t, 0.55), 0, 255)
        g = np.clip(55.0 + 200.0 * np.power(np.clip((t - 0.22) / 0.78, 0.0, 1.0), 0.9), 0, 255)
        b = np.clip(85.0 * (1.0 - t) + 255.0 * np.power(np.clip((t - 0.65) / 0.35, 0.0, 1.0), 1.2), 0, 255)
        return np.stack([r, g, b], axis=1).astype(np.uint8)

    if mode == "pressure":
        p = np.abs(data_dict.get("pressure", np.zeros(n, dtype=np.float32)))
        if n > 0 and float(np.max(p)) > 1e5:
            p = p * 1e-9  # Auto-convert Pa -> GPa
        t = np.clip(p / 12.0, 0.0, 1.0)
        r = np.clip(42.0 + 213.0 * np.power(t, 0.60), 0, 255)
        g = np.clip(70.0 + 185.0 * np.sin(t * math.pi * 0.85), 0, 255)
        b = np.clip(155.0 * (1.0 - 0.78 * t), 0, 255)
        return np.stack([r, g, b], axis=1).astype(np.uint8)

    # Default: Material Types + Thermal Incandescence Glow
    mat_id = np.clip(data_dict.get("mat_id", np.zeros(n, dtype=np.int32)).astype(np.int32), 0, len(MAT_RGB_LUT) - 1)
    rgb = MAT_RGB_LUT[mat_id].astype(np.float32)

    # Slight tint differentiation for projectile core vs armor
    is_proj = data_dict.get("is_proj")
    if is_proj is not None:
        pmask = is_proj > 0
        if np.any(pmask):
            rgb[pmask, 0] = np.clip(rgb[pmask, 0] * 0.95 + 18.0, 0, 255)
            rgb[pmask, 1] = np.clip(rgb[pmask, 1] * 0.98 + 10.0, 0, 255)

    # Thermal incandescence glow for white-hot / glowing ejecta (T > 950 K)
    tmp = data_dict.get("temperature")
    if tmp is not None:
        hot = tmp > 950.0
        if np.any(hot):
            g = np.clip((tmp[hot] - 950.0) / 2200.0, 0.0, 1.0)
            rgb[hot, 0] = rgb[hot, 0] * (1.0 - g) + 255.0 * g
            rgb[hot, 1] = rgb[hot, 1] * (1.0 - g) + (120.0 + 135.0 * g) * g
            rgb[hot, 2] = rgb[hot, 2] * (1.0 - g) + (30.0 + 190.0 * (g ** 2)) * g

    # V9.2.1 Dynamic Fire -> Dark Smoke ramp for detonated HE gas (mat_id == 3, damage > 0.85)
    dmg = data_dict.get("damage")
    if dmg is not None and tmp is not None:
        det_gas = (mat_id == 3) & (dmg > 0.85)
        if np.any(det_gas):
            tg = tmp[det_gas]
            r_g = np.full(tg.shape, 54.0, dtype=np.float32)
            g_g = np.full(tg.shape, 58.0, dtype=np.float32)
            b_g = np.full(tg.shape, 64.0, dtype=np.float32)

            m_lo = (tg >= 680.0) & (tg < 1200.0)
            if np.any(m_lo):
                f = ((tg[m_lo] - 680.0) / 520.0) ** 2
                r_g[m_lo] = 54.0 + (215.0 - 54.0) * f
                g_g[m_lo] = 58.0 + (78.0 - 58.0) * f
                b_g[m_lo] = 64.0 + (24.0 - 64.0) * f

            m_md = (tg >= 1200.0) & (tg < 2200.0)
            if np.any(m_md):
                f = (tg[m_md] - 1200.0) / 1000.0
                r_g[m_md] = 215.0 + 40.0 * f
                g_g[m_md] = 78.0 + 127.0 * f
                b_g[m_md] = 24.0 + 64.0 * f

            m_hi = tg >= 2200.0
            if np.any(m_hi):
                f = np.clip((tg[m_hi] - 2200.0) / 1300.0, 0.0, 1.0)
                r_g[m_hi] = 255.0
                g_g[m_hi] = 205.0 + 48.0 * f
                b_g[m_hi] = 88.0 + 145.0 * f

            rgb[det_gas, 0] = r_g
            rgb[det_gas, 1] = g_g
            rgb[det_gas, 2] = b_g

    return np.clip(rgb, 0, 255).astype(np.uint8)


class GPUViewport3D(QOpenGLWidget):
    """Hardware-accelerated OpenGL 3.3 Core 3D Particle Viewport."""

    stats_updated = Signal(float, int)  # (fps, particle_count)

    def __init__(self, parent=None):
        super().__init__(parent)
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setSamples(4)
        self.setFormat(fmt)

        self.setMinimumSize(480, 320)
        self.setFocusPolicy(Qt.StrongFocus)

        # Camera state (spherical orbit around target)
        self.domain = np.array([1.8, 1.0, 0.8], dtype=np.float32)
        self.target = self.domain * 0.5
        self.azimuth = math.radians(-35.0)
        self.elevation = math.radians(18.0)
        self.distance = 2.15
        self.fov_deg = 42.0

        # Rendering controls
        self.color_mode = "mat_id"
        self.point_size_mult = 1.0
        self.spall_size_scale = 0.55
        self.hide_he = False
        self.translucent_media = True
        self.follow_shell = False
        self.follow_armor = False
        self.show_box = True

        # Normalized [0..1] slice bounds
        self.slice_min_norm = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.slice_max_norm = np.array([1.0, 1.0, 1.0], dtype=np.float32)

        # Cached frame data on CPU for instant colormap / spall-scale re-coloring
        self._pos = None
        self._data = None
        self._num_particles = 0
        self._dirty_gpu = False
        self._dirty_lines = True

        # GL object handles
        self._p_prog = 0
        self._l_prog = 0
        self._p_vao = 0
        self._p_vbo_pos = 0
        self._p_vbo_col = 0
        self._p_vbo_scl = 0
        self._l_vao = 0
        self._l_vbo = 0
        self._l_count = 0
        self._gl_ready = False
        # V9.2.0 GPU VRAM VBO Frame Ring Cache (up to 24 frames / 3.2 GB VRAM for instant 144 FPS playback!)
        self._vram_cache = OrderedDict()  # key -> (vao, vbo_pos, vbo_col, vbo_scl, n_pts, nbytes)
        self._vram_cache_bytes = 0
        self._vram_cache_limit = int(3.2 * 1024 * 1024 * 1024)
        self._active_frame_key = None
        self._active_vao = 0

        # Mouse interaction
        self._last_mouse = None
        self._drag_mode = None

        # FPS tracking
        self._fps_t0 = time.perf_counter()
        self._fps_frames = 0
        self._last_fps = 60.0
        self.light_theme = False

    def set_light_theme(self, enabled: bool):
        self.light_theme = bool(enabled)
        self.update()

    # --- OpenGL Lifecycle --------------------------------------------------
    def initializeGL(self):
        self._gl_failed = False
        if not _OPENGL_IMPORT_OK or GL is None:
            self._gl_failed = True
            self._gl_ready = False
            return
        try:
            GL.glClearColor(0.055, 0.075, 0.115, 1.0)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)

            self._p_prog = _link_program(PARTICLE_VERT_SRC, PARTICLE_FRAG_SRC)
            self._l_prog = _link_program(LINE_VERT_SRC, LINE_FRAG_SRC)

            self._p_vao = GL.glGenVertexArrays(1)
            self._p_vbo_pos, self._p_vbo_col, self._p_vbo_scl = GL.glGenBuffers(3)

            GL.glBindVertexArray(self._p_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._p_vbo_pos)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._p_vbo_col)
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_UNSIGNED_BYTE, GL.GL_TRUE, 0, ctypes.c_void_p(0))

            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._p_vbo_scl)
            GL.glEnableVertexAttribArray(2)
            GL.glVertexAttribPointer(2, 1, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
            GL.glBindVertexArray(0)

            self._l_vao = GL.glGenVertexArrays(1)
            self._l_vbo = GL.glGenBuffers(1)
            GL.glBindVertexArray(self._l_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._l_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(0))
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_FLOAT, GL.GL_FALSE, 24, ctypes.c_void_p(12))
            GL.glBindVertexArray(0)

            self._gl_ready = True
            self._rebuild_domain_lines()
            if self._dirty_gpu and self._pos is not None:
                self._upload_particles_to_gpu()
        except Exception as e:
            print(f"[VIEWPORT] OpenGL 3.3 Core unavailable ({e}) — activating CPU software 3D fallback.")
            self._gl_failed = True
            self._gl_ready = False

    def resizeGL(self, w: int, h: int):
        if getattr(self, "_gl_ready", False) and GL is not None:
            GL.glViewport(0, 0, max(1, w), max(1, h))

    def _rebuild_domain_lines(self):
        if not self._gl_ready:
            return
        lx, ly, lz = float(self.domain[0]), float(self.domain[1]), float(self.domain[2])
        verts = []

        def add_line(p0, p1, c):
            verts.extend([p0[0], p0[1], p0[2], c[0], c[1], c[2]])
            verts.extend([p1[0], p1[1], p1[2], c[0], c[1], c[2]])

        # Domain bounding box (subtle slate-cyan)
        bc = (0.20, 0.34, 0.48)
        corners = [
            (0, 0, 0), (lx, 0, 0), (lx, ly, 0), (0, ly, 0),
            (0, 0, lz), (lx, 0, lz), (lx, ly, lz), (0, ly, lz),
        ]
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ]
        for a, b in edges:
            add_line(corners[a], corners[b], bc)

        # Floor grid on y = 0
        gc = (0.12, 0.18, 0.26)
        nx = max(2, int(round(lx / 0.2)))
        nz = max(2, int(round(lz / 0.2)))
        for i in range(1, nx):
            x = i * lx / nx
            add_line((x, 0.0, 0.0), (x, 0.0, lz), gc)
        for k in range(1, nz):
            z = k * lz / nz
            add_line((0.0, 0.0, z), (lx, 0.0, z), gc)

        # Origin RGB axis triad
        ax = min(lx, ly, lz) * 0.22
        add_line((0, 0, 0), (ax, 0, 0), (0.95, 0.28, 0.28))
        add_line((0, 0, 0), (0, ax, 0), (0.25, 0.90, 0.42))
        add_line((0, 0, 0), (0, 0, ax), (0.28, 0.65, 0.98))

        arr = np.asarray(verts, dtype=np.float32)
        self._l_count = len(arr) // 6
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._l_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, arr.nbytes, arr, GL.GL_STATIC_DRAW)
        self._dirty_lines = False

    def _vram_key(self, frame_key: str):
        if not frame_key:
            return None
        return (frame_key, self.color_mode, round(float(self.spall_size_scale), 2), bool(self.hide_he), bool(self.translucent_media))

    def try_bind_vram_frame(self, frame_key: str) -> bool:
        """Instant 0-ms GPU VRAM hit: switches directly to a cached VAO without touching CPU/disk."""
        if not self._gl_ready or self.follow_shell or self.follow_armor:
            return False
        vk = self._vram_key(frame_key)
        if vk is None or vk not in self._vram_cache:
            return False
        entry = self._vram_cache[vk]
        self._vram_cache.move_to_end(vk)
        self._active_frame_key = frame_key
        self._active_vao = entry[0]
        self._num_particles = entry[4]
        self._dirty_gpu = False
        self.update()
        return True

    def clear_vram_cache(self):
        """Releases all cached GPU VRAM frame VBOs (called before starting a CUDA simulation)."""
        if not self._vram_cache:
            return
        if self._gl_ready and GL is not None:
            try:
                self.makeCurrent()
                for vao, vp, vc, vs, _, _ in self._vram_cache.values():
                    GL.glDeleteVertexArrays(1, [vao])
                    GL.glDeleteBuffers(3, [vp, vc, vs])
                self.doneCurrent()
            except Exception:
                pass
        self._vram_cache.clear()
        self._vram_cache_bytes = 0
        self._active_vao = self._p_vao
        # Reset particle count so paintGL never draws from an empty/unallocated fallback VBO!
        self._num_particles = 0
        self._dirty_gpu = bool(self._pos is not None and len(self._pos) > 0)

    def _upload_particles_to_gpu(self):
        if not self._gl_ready or self._pos is None:
            return
        vk = self._vram_key(self._active_frame_key)
        if vk is not None and vk in self._vram_cache:
            entry = self._vram_cache[vk]
            self._vram_cache.move_to_end(vk)
            self._active_vao = entry[0]
            self._num_particles = entry[4]
            self._dirty_gpu = False
            return

        pos = np.ascontiguousarray(self._pos, dtype=np.float32)
        n = len(pos)
        if n == 0:
            self._num_particles = 0
            self._dirty_gpu = False
            return

        cols = np.ascontiguousarray(compute_particle_colors(pos, self._data, self.color_mode), dtype=np.uint8)
        scales = np.ones(n, dtype=np.float32)
        dmg = self._data.get("damage")
        if dmg is not None:
            broken = dmg > 0.65
            scales[broken] = float(self.spall_size_scale)
        if self.hide_he:
            mat_id = self._data.get("mat_id")
            if mat_id is not None:
                scales[mat_id == 3] = 0.0
        if getattr(self, "translucent_media", False):
            mat_id = self._data.get("mat_id")
            if mat_id is not None:
                is_tr = (mat_id == 22) | (mat_id == 24) | (mat_id == 25) | (mat_id == 29)
                scales[is_tr] = -np.abs(scales[is_tr])

        est_b = pos.nbytes + cols.nbytes + scales.nbytes
        if vk is not None and est_b <= self._vram_cache_limit // 2:
            # Evict oldest VRAM frames to stay strictly under 3.2 GB VRAM budget
            while (len(self._vram_cache) >= 24 or (self._vram_cache_bytes + est_b) > self._vram_cache_limit) and self._vram_cache:
                _, (ov, op, oc, os_, _, ob) = self._vram_cache.popitem(last=False)
                GL.glDeleteVertexArrays(1, [ov])
                GL.glDeleteBuffers(3, [op, oc, os_])
                self._vram_cache_bytes -= ob

            vao = GL.glGenVertexArrays(1)
            vp, vc, vs = GL.glGenBuffers(3)
            GL.glBindVertexArray(vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vp)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))

            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vc)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, cols.nbytes, cols, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(1)
            GL.glVertexAttribPointer(1, 3, GL.GL_UNSIGNED_BYTE, GL.GL_TRUE, 0, ctypes.c_void_p(0))

            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vs)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, scales.nbytes, scales, GL.GL_STATIC_DRAW)
            GL.glEnableVertexAttribArray(2)
            GL.glVertexAttribPointer(2, 1, GL.GL_FLOAT, GL.GL_FALSE, 0, ctypes.c_void_p(0))
            GL.glBindVertexArray(0)

            self._vram_cache[vk] = (vao, vp, vc, vs, n, est_b)
            self._vram_cache_bytes += est_b
            self._active_vao = vao
            self._num_particles = n
            self._dirty_gpu = False
            return

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._p_vbo_pos)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, pos.nbytes, pos, GL.GL_DYNAMIC_DRAW)

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._p_vbo_col)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, cols.nbytes, cols, GL.GL_DYNAMIC_DRAW)

        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._p_vbo_scl)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, scales.nbytes, scales, GL.GL_DYNAMIC_DRAW)

        self._active_vao = self._p_vao
        self._num_particles = n
        self._dirty_gpu = False

    def _paint_cpu_fallback(self):
        """Software CPU 3D viewport fallback for devices without OpenGL 3.3 Core / dedicated GPU."""
        w = max(64, self.width())
        h = max(64, self.height())
        painter = QPainter(self)
        try:
            if self._pos is None or len(self._pos) == 0:
                painter.fillRect(0, 0, w, h, Qt.lightGray if self.light_theme else Qt.black)
                painter.setPen(Qt.black if self.light_theme else Qt.white)
                painter.drawText(self.rect(), Qt.AlignCenter, "CPU Software 3D Mode (No OpenGL 3.3 GPU) — Ready")
                return
            from render_3d_batch import fast_render_3d_viewport
            az_deg = math.degrees(self.azimuth)
            el_deg = math.degrees(self.elevation)
            zoom_v = max(0.35, min(3.5, 2.2 / max(0.25, float(self.distance))))
            im = fast_render_3d_viewport(
                self._pos, self._data or {}, visual_mode=self.color_mode,
                azimuth=az_deg, elevation=el_deg, slice_mode="none",
                domain_size=tuple(float(x) for x in self.domain),
                width=min(w, 960), height=min(h, 540), zoom=zoom_v,
                smooth_surface=False, cinema_fx=False, light_theme=self.light_theme
            )
            arr = np.asarray(im.convert("RGB"))
            qim = QImage(arr.data, arr.shape[1], arr.shape[0], arr.strides[0], QImage.Format_RGB888).copy()
            painter.drawImage(self.rect(), qim)
        finally:
            painter.end()

    def paintGL(self):
        if getattr(self, "_gl_failed", False) or not getattr(self, "_gl_ready", False) or GL is None:
            self._paint_cpu_fallback()
            return
        if self.light_theme:
            GL.glClearColor(0.68, 0.84, 0.96, 1.0)
        else:
            GL.glClearColor(0.055, 0.075, 0.115, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)

        if self._dirty_lines:
            self._rebuild_domain_lines()
        if self._dirty_gpu:
            self._upload_particles_to_gpu()

        w = max(1, self.width())
        h = max(1, self.height())
        aspect = float(w) / float(h)

        ce = math.cos(self.elevation)
        eye = self.target + np.array([
            self.distance * ce * math.sin(self.azimuth),
            self.distance * math.sin(self.elevation),
            self.distance * ce * math.cos(self.azimuth),
        ], dtype=np.float32)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        mv = _look_at(eye, self.target, up)
        proj = _perspective(self.fov_deg, aspect, 0.02, 40.0)
        mvp = proj @ mv

        # 1. Draw domain wireframe & floor grid
        if self.show_box and self._l_count > 0:
            GL.glUseProgram(self._l_prog)
            loc_mvp = GL.glGetUniformLocation(self._l_prog, "uMVP")
            GL.glUniformMatrix4fv(loc_mvp, 1, GL.GL_TRUE, mvp)
            GL.glBindVertexArray(self._l_vao)
            GL.glDrawArrays(GL.GL_LINES, 0, self._l_count)
            GL.glBindVertexArray(0)

        # 2. Draw particles via GPU VBO (guard against unbound/empty VAO)
        draw_vao = self._active_vao if self._active_vao else self._p_vao
        if self._num_particles > 0 and draw_vao:
            GL.glUseProgram(self._p_prog)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._p_prog, "uMVP"), 1, GL.GL_TRUE, mvp)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._p_prog, "uMV"), 1, GL.GL_TRUE, mv)

            # Adaptive point size scaled by viewport height & particle density
            density_f = 1.0 if self._num_particles < 120000 else (0.78 if self._num_particles < 400000 else 0.58)
            pt_scale = float(h) * 0.0115 * self.point_size_mult * density_f
            GL.glUniform1f(GL.glGetUniformLocation(self._p_prog, "uPointScale"), pt_scale)

            smin = self.slice_min_norm * self.domain
            smax = self.slice_max_norm * self.domain
            GL.glUniform3f(GL.glGetUniformLocation(self._p_prog, "uSliceMin"), float(smin[0]), float(smin[1]), float(smin[2]))
            GL.glUniform3f(GL.glGetUniformLocation(self._p_prog, "uSliceMax"), float(smax[0]), float(smax[1]), float(smax[2]))

            GL.glBindVertexArray(draw_vao)
            # Pass 0: Opaque solids (depth write ON)
            GL.glUniform1i(GL.glGetUniformLocation(self._p_prog, "uPass"), 0)
            GL.glUniform1f(GL.glGetUniformLocation(self._p_prog, "uAlpha"), 1.0)
            GL.glDisable(GL.glBlend if hasattr(GL, "glBlend") else GL.GL_BLEND)
            GL.glDepthMask(GL.GL_TRUE)
            GL.glDrawArrays(GL.GL_POINTS, 0, self._num_particles)
            # Pass 1: Translucent Gel / Glass / Water / Ice (alpha-blended, depth write OFF)
            if getattr(self, "translucent_media", False):
                GL.glUniform1i(GL.glGetUniformLocation(self._p_prog, "uPass"), 1)
                GL.glUniform1f(GL.glGetUniformLocation(self._p_prog, "uAlpha"), 0.22)
                GL.glEnable(GL.GL_BLEND)
                GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
                GL.glDepthMask(GL.GL_FALSE)
                GL.glDrawArrays(GL.GL_POINTS, 0, self._num_particles)
                GL.glDepthMask(GL.GL_TRUE)
                GL.glDisable(GL.GL_BLEND)
            GL.glBindVertexArray(0)

        # Track live FPS
        self._fps_frames += 1
        now = time.perf_counter()
        dt = now - self._fps_t0
        if dt >= 0.4:
            self._last_fps = self._fps_frames / dt
            self._fps_frames = 0
            self._fps_t0 = now
            self.stats_updated.emit(self._last_fps, self._num_particles)

    # --- Public Data & Camera API ------------------------------------------
    def set_domain(self, lx: float, ly: float, lz: float, reset_camera: bool = False):
        new_dom = np.array([float(lx), float(ly), float(lz)], dtype=np.float32)
        if not np.allclose(new_dom, self.domain):
            self.domain = new_dom
            self._dirty_lines = True
            if reset_camera:
                self.reset_camera()
            self.update()

    def set_frame_data(self, pos: np.ndarray, data_dict: dict, domain=None, frame_key: str = None):
        if domain is not None:
            self.set_domain(domain[0], domain[1], domain[2], reset_camera=False)
        self._active_frame_key = frame_key
        self._pos = pos
        self._data = data_dict
        self._dirty_gpu = True

        # Auto-tracking: Follow Shell or Follow Armor
        if pos is not None and len(pos) > 0:
            ip = data_dict.get("is_proj")
            dmg = data_dict.get("damage")
            if self.follow_shell and ip is not None:
                m = (ip > 0) & (dmg < 0.85) if dmg is not None else (ip > 0)
                if np.any(m):
                    self.target = np.mean(pos[m], axis=0).astype(np.float32)
            elif self.follow_armor and ip is not None:
                m = (ip == 0) & (dmg < 0.70) if dmg is not None else (ip == 0)
                if np.any(m):
                    self.target = np.mean(pos[m], axis=0).astype(np.float32)

        self.update()

    def set_color_mode(self, mode: str):
        self.color_mode = mode
        if self._pos is not None:
            self._dirty_gpu = True
            self.update()

    def set_point_size(self, mult: float):
        self.point_size_mult = max(0.3, min(3.0, float(mult)))
        self.update()

    def set_spall_scale(self, scale: float):
        self.spall_size_scale = max(0.0, min(1.5, float(scale)))
        if self._pos is not None:
            self._dirty_gpu = True
            self.update()

    def set_hide_he(self, hide: bool):
        self.hide_he = bool(hide)
        if self._pos is not None:
            self._dirty_gpu = True
            self.update()

    def set_translucent_media(self, enabled: bool):
        self.translucent_media = bool(enabled)
        if self._pos is not None:
            self._dirty_gpu = True
            self.update()

    def set_slice_bounds(self, min_xyz, max_xyz):
        self.slice_min_norm = np.asarray(min_xyz, dtype=np.float32)
        self.slice_max_norm = np.asarray(max_xyz, dtype=np.float32)
        self.update()

    def set_view_preset(self, preset: str):
        self.target = self.domain * 0.5
        diag = float(np.linalg.norm(self.domain))
        self.distance = max(0.9, diag * 0.98)
        p = preset.lower()
        if p == "side":
            self.azimuth = 0.0
            self.elevation = 0.0
        elif p == "top":
            self.azimuth = 0.0
            self.elevation = math.radians(88.0)
        elif p == "front":
            self.azimuth = math.radians(-90.0)
            self.elevation = 0.0
        elif p == "rear":
            self.azimuth = math.radians(90.0)
            self.elevation = 0.0
        else:  # iso
            self.azimuth = math.radians(-35.0)
            self.elevation = math.radians(18.0)
        self.update()

    def reset_camera(self):
        self.set_view_preset("iso")

    # --- Mouse Orbit / Pan / Zoom ------------------------------------------
    def mousePressEvent(self, event):
        self._last_mouse = event.position()
        if event.button() == Qt.LeftButton and not (event.modifiers() & Qt.ControlModifier):
            self._drag_mode = "orbit"
        elif event.button() in (Qt.RightButton, Qt.MiddleButton) or (event.button() == Qt.LeftButton and (event.modifiers() & Qt.ControlModifier)):
            self._drag_mode = "pan"

    def mouseMoveEvent(self, event):
        if self._last_mouse is None or self._drag_mode is None:
            return
        pos = event.position()
        dx = float(pos.x() - self._last_mouse.x())
        dy = float(pos.y() - self._last_mouse.y())
        self._last_mouse = pos

        if self._drag_mode == "orbit":
            self.azimuth -= dx * 0.0075
            self.elevation = max(math.radians(-88.0), min(math.radians(88.0), self.elevation + dy * 0.0075))
            self.update()
        elif self._drag_mode == "pan":
            scale = self.distance * 0.0018
            right = np.array([math.cos(self.azimuth), 0.0, -math.sin(self.azimuth)], dtype=np.float32)
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            self.target = self.target - right * (dx * scale) + up * (dy * scale)
            self.update()

    def mouseReleaseEvent(self, event):
        self._drag_mode = None
        self._last_mouse = None

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        factor = 0.88 if delta > 0 else 1.13
        self.distance = max(0.22, min(12.0, self.distance * factor))
        self.update()
