"""Depth-tested orthographic CAD viewport with canonical face picking."""
import ctypes
import math
import numpy as np
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
from PySide6.QtCore import Qt

from .engine import ROOT


STOCK = 0xBCCDE2
HIGHLIGHT = 0xFFAB36
PALETTE = (0x2466EF, 0x00B89D, 0x965DF2, 0xDB6083, 0x189FCC, 0xC79923, 0x42AF55, 0x5466BC)
VIEWS = {"等轴": (-.92, .68), "俯视": (-math.pi/2, math.pi/2),
         "正视": (-math.pi/2, 0.), "右视": (0., 0.)}


class Mesh:
    def __init__(self, faces):
        vertices, triangles, labels = [], [], []
        offset = 0
        for i, face in enumerate(faces):
            if face["face_id"] != i:
                raise ValueError("网格面号与规范面序不一致")
            if not face["triangles"]:
                continue
            v = np.asarray(face["vertices"], np.float64).reshape(-1, 3)
            t = np.asarray(face["triangles"], np.int32).reshape(-1, 3)
            if t.min() < 0 or t.max() >= len(v) or not np.isfinite(v).all():
                raise ValueError("无效的显示网格")
            vertices.append(v)
            triangles.append(t + offset)
            labels.append(np.full(len(t), i, np.int32))
            offset += len(v)
        points = np.concatenate(vertices)
        self.indices = np.concatenate(triangles)
        self.ids = np.concatenate(labels)
        self.count = len(faces)
        self.center = (points.min(0) + points.max(0)) / 2
        points -= self.center
        self.radius = max(np.linalg.norm(points, axis=1).max(), 1e-10)
        self.points = (points / self.radius).astype(np.float32)
        # STEP faces have separate vertex arrays. Smooth only within one surface.
        a, b, c = self.points[self.indices.T]
        normals = np.cross(b - a, c - a)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-20)
        self.normals = np.zeros_like(self.points)
        for corners in self.indices.T:
            np.add.at(self.normals, corners, normals)
        self.normals /= np.maximum(np.linalg.norm(self.normals, axis=1, keepdims=True), 1e-20)


class Viewport(W.QWidget):
    picked = C.Signal(int)
    hovered = C.Signal(int)
    zoomChanged = C.Signal(int)

    def __init__(self):
        super().__init__()
        lib = ROOT / "outputs/desktop/brep_raster.dll"
        if not lib.exists():
            raise RuntimeError("缺少本地渲染库，请先运行 python scripts/build_desktop.py --renderer-only")
        self.lib = ctypes.CDLL(str(lib))
        self.draw = self.lib.draw_mesh
        self.draw.argtypes = [ctypes.c_int]*3 + [ctypes.c_void_p]*8
        self.draw.restype = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(250, 130)
        self.mesh = self.image = self.ids = self.press = None
        self.caption = "打开 STEP 零件，或将文件拖入窗口"
        self.axis, self.cut = None, .5
        self.az, self.el = VIEWS["等轴"]
        self.pan = np.zeros(2)
        self.pivot = np.zeros(3, np.float32)
        self.zoom = 1.
        self.dragged = False
        self.colors = {}
        self.selected = set()
        self.face = None
        self.xray = self.isolate = False

    def load(self, mesh):
        self.mesh = mesh
        self.colors, self.selected, self.face = {}, set(), None
        self.axis, self.cut = None, .5
        self.set_view("等轴")

    def capture(self):
        """Keep geometry by reference and copy mutable camera and selection fields."""
        return dict(mesh=self.mesh, az=self.az, el=self.el, pan=self.pan.copy(), pivot=self.pivot.copy(),
                    zoom=self.zoom, colors=self.colors.copy(), selected=self.selected.copy(), face=self.face,
                    xray=self.xray, isolate=self.isolate, axis=self.axis, cut=self.cut)

    def restore_pose(self, state):
        for key in ("az", "el", "pan", "pivot", "zoom"):
            setattr(self, key, state[key])
        self.zoomChanged.emit(round(self.zoom*100))

    def restore(self, state):
        self.restore_pose(state)
        for key in ("mesh", "colors", "selected", "face", "xray", "isolate", "axis", "cut"):
            setattr(self, key, state[key])
        self.refresh()

    def refresh(self):
        self.image = None
        self.update()

    def set_view(self, view=None):
        if view:
            self.az, self.el = VIEWS[view]
        self.pan[:] = 0
        self.zoom = 1.
        self.pivot[:] = 0
        if self.mesh and self.isolate:
            ids = self.selected or set(self.colors)
            mask = np.isin(self.mesh.ids, list(ids))
            if mask.any():
                points = self.mesh.points[self.mesh.indices[mask].ravel()]
                self.pivot[:] = (points.min(0) + points.max(0))/2
                radius = np.linalg.norm(points - self.pivot, axis=1).max()
                self.zoom = min(40., 1. / max(radius, 1.e-6))
        self.zoomChanged.emit(round(self.zoom*100))
        self.refresh()

    def rotation(self):
        a, b = math.sin(self.az), math.cos(self.az)
        c, d = math.sin(self.el), math.cos(self.el)
        return np.array([[-a, b, 0], [b*c, a*c, -d], [b*d, a*d, c]], np.float32)

    def style_faces(self):
        colors = np.full(self.mesh.count, STOCK, np.uint32)
        ghost = np.zeros(self.mesh.count, np.int32)
        for i, color in self.colors.items():
            colors[i] = color
        keep = self.selected or set(self.colors)
        if keep:
            outside = np.ones(len(colors), bool)
            outside[list(keep)] = False
            if self.isolate:
                colors[outside] = 0
            elif self.xray:
                ghost[outside] = 1
                colors[outside] = 0xE2ECFA
            elif self.selected:
                colors[outside] = STOCK
        if self.face is not None:
            colors[self.face] = HIGHLIGHT
        return colors, ghost

    def render_mesh(self):
        m = self.mesh
        # Supersample static views. During mouse drags keep one sample per pixel.
        self.ratio = min(2., 1. if self.press else max(1.5, self.devicePixelRatioF()),
                         3200 / max(self.width(), self.height()))
        w, h = max(1, round(self.width()*self.ratio)), max(1, round(self.height()*self.ratio))
        rot = self.rotation()
        data = np.empty((len(m.points), 5), np.float32)
        data[:, :3] = (m.points - self.pivot) @ rot.T
        data[:, :2] *= min(w, h) * .46 * self.zoom
        data[:, :2] += np.array([w/2, h/2]) + self.pan * self.ratio
        data[:, 3] = 1
        if self.axis is not None:
            values = m.points[:, self.axis]
            data[:, 3] = values.min() + self.cut * np.ptp(values) - values
        data[:, 4] = m.normals @ (rot.T @ np.array([-.31, -.61, .73], np.float32))
        colors, ghost = self.style_faces()
        pixels = np.full((h, w), 0xFFF3F7FC, np.uint32)
        grid = max(1, round(21*self.ratio))
        pixels[grid//2::grid, grid//2::grid] = 0xFFBBCBE0
        self.ids = np.full((h, w), -1, np.int32)
        depth = np.full((h, w), -np.inf, np.float32)
        buffers = (data, m.indices, m.ids, colors, ghost, pixels, self.ids, depth)
        self.draw(w, h, len(m.indices), *(a.ctypes.data for a in buffers))
        self.image = G.QImage(pixels.data, w, h, 4*w, G.QImage.Format_RGB32).copy()

    def paintEvent(self, event):
        if self.mesh and self.image is None:
            self.render_mesh()
        with G.QPainter(self) as p:
            p.setRenderHint(G.QPainter.Antialiasing)
            p.setRenderHint(G.QPainter.SmoothPixmapTransform)
            if not self.mesh:
                p.fillRect(self.rect(), G.QColor("#f3f7fc"))
                p.setPen(G.QColor("#536887"))
                p.drawText(self.rect(), Qt.AlignCenter, self.caption)
                return
            p.drawImage(self.rect(), self.image)
            origin = C.QPointF(58, self.height()-57)
            rot = self.rotation()
            p.setFont(G.QFont("Segoe UI", 9, G.QFont.Bold))
            for i in np.argsort(rot[2]):
                pen = G.QPen(G.QColor(("#dc5673", "#039e88", "#255de0")[i]), 2.3)
                p.setPen(pen)
                arm = C.QPointF(float(rot[0,i]), float(rot[1,i]))
                if arm.manhattanLength() < .05:
                    p.drawEllipse(origin, 3., 3.)
                    continue
                p.drawLine(origin, origin + arm * 30.)
                p.drawText(origin + arm * 41. + C.QPointF(-4, 4), "XYZ"[i])
            if self.axis is not None:
                values = self.mesh.points[:, self.axis]
                mm = self.mesh.center[self.axis] + self.mesh.radius*(values.min() + self.cut*np.ptp(values))
                p.setPen(G.QColor("#304f77"))
                p.drawText(16, 26, f"剖切   {'XYZ'[self.axis]} ≤ {mm:.2f} mm")

    def resizeEvent(self, event):
        self.refresh()

    def at(self, point):
        if self.mesh is None:
            return -1
        if self.image is None:
            self.render_mesh()
        x, y = int(point.x()*self.ratio), int(point.y()*self.ratio)
        if 0 <= y < self.ids.shape[0] and 0 <= x < self.ids.shape[1]:
            return int(self.ids[y, x])
        return -1

    def mousePressEvent(self, event):
        self.press = event.position()
        self.dragged = False
        self.last = self.press
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        pt = event.position()
        if self.press is None:
            self.hovered.emit(self.at(pt))
            return
        if not self.dragged and (pt-self.press).manhattanLength() < 3:
            return
        self.dragged = True
        delta = pt - self.last
        if event.buttons() == Qt.LeftButton and not event.modifiers() & Qt.ShiftModifier:
            self.az -= delta.x() / 155
            self.el = min(math.pi/2, max(-math.pi/2, self.el + delta.y()/155))
        else:
            self.pan += (delta.x(), delta.y())
        self.last = pt
        self.refresh()

    def mouseReleaseEvent(self, event):
        self.unsetCursor()
        self.press = None
        if not self.dragged and event.button() == Qt.LeftButton:
            self.picked.emit(self.at(event.position()))
        self.refresh()

    def leaveEvent(self, event):
        self.hovered.emit(-1)

    def wheelEvent(self, event):
        if not self.mesh:
            return
        zoom = min(40., max(.1, self.zoom * 1.15**(event.angleDelta().y()/120)))
        cursor = np.array([event.position().x()-self.width()/2, event.position().y()-self.height()/2])
        self.pan = cursor + (self.pan - cursor) * (zoom / self.zoom)
        self.zoom = zoom
        self.zoomChanged.emit(round(zoom*100))
        self.refresh()

    def mouseDoubleClickEvent(self, event):
        self.press = None
        self.dragged = True
        self.set_view()
