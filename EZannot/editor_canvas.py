"""High-performance double-buffered annotation canvas with SAM2 prompts and vertex editing."""

from __future__ import annotations

import math
from typing import Callable, Optional

import cv2
import numpy as np
import wx

from .tools import compute_area, normalize_open_polygon, point_in_polygon

TOOL_SAM_CLICK = 'sam_click'
TOOL_SAM_BOX = 'sam_box'
TOOL_POLYGON = 'polygon'
TOOL_EDIT = 'edit'


def hit_test_polygon(polygons: list[list[tuple[int, int]]], img_x: float, img_y: float) -> Optional[int]:
	"""Return index of smallest-area polygon containing (img_x, img_y), or None."""
	best_idx = None
	best_area = float('inf')
	for idx, poly in enumerate(polygons):
		pts = normalize_open_polygon(poly)
		if len(pts) < 3:
			continue
		if point_in_polygon(img_x, img_y, pts):
			area = compute_area(pts)
			if area < best_area:
				best_area = area
				best_idx = idx
	return best_idx


def hit_test_vertex(
	polygons: list[list[tuple[int, int]]],
	img_x: float,
	img_y: float,
	radius_img: float,
) -> Optional[tuple[int, int]]:
	"""Return (poly_idx, vertex_idx) for the nearest vertex within radius_img, or None."""
	best = None
	best_d2 = radius_img * radius_img
	for pi, poly in enumerate(polygons):
		pts = normalize_open_polygon(poly)
		for vi, (px, py) in enumerate(pts):
			d2 = (px - img_x) ** 2 + (py - img_y) ** 2
			if d2 <= best_d2:
				best_d2 = d2
				best = (pi, vi)
	return best


def _closest_point_on_segment(
	px: float,
	py: float,
	ax: float,
	ay: float,
	bx: float,
	by: float,
) -> tuple[float, float, float]:
	vx, vy = bx - ax, by - ay
	seg_len2 = vx * vx + vy * vy
	if seg_len2 <= 1e-9:
		return ax, ay, math.hypot(px - ax, py - ay)
	t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / seg_len2))
	cx, cy = ax + t * vx, ay + t * vy
	return cx, cy, math.hypot(px - cx, py - cy)


def hit_test_edge(
	polygons: list[list[tuple[int, int]]],
	img_x: float,
	img_y: float,
	dist_img: float,
) -> Optional[tuple[int, int, tuple[int, int]]]:
	"""Return (poly_idx, insert_after_idx, (ix, iy)) for nearest edge within dist_img."""
	best = None
	best_d = dist_img
	for pi, poly in enumerate(polygons):
		pts = normalize_open_polygon(poly)
		n = len(pts)
		if n < 3:
			continue
		for vi in range(n):
			ax, ay = pts[vi]
			bx, by = pts[(vi + 1) % n]
			cx, cy, d = _closest_point_on_segment(img_x, img_y, ax, ay, bx, by)
			if d <= best_d:
				best_d = d
				best = (pi, vi, (int(round(cx)), int(round(cy))))
	return best


def zoom_around_point(
	old_scale: float,
	new_scale: float,
	old_offset_x: float,
	old_offset_y: float,
	cursor_x: float,
	cursor_y: float,
) -> tuple[float, float]:
	"""Compute new (offset_x, offset_y) so the image point under cursor stays fixed."""
	if old_scale <= 0:
		return old_offset_x, old_offset_y
	img_x = (cursor_x - old_offset_x) / old_scale
	img_y = (cursor_y - old_offset_y) / old_scale
	new_ox = cursor_x - img_x * new_scale
	new_oy = cursor_y - img_y * new_scale
	return new_ox, new_oy


class AnnotationCanvas(wx.Panel):
	"""Double-buffered, zoom/pan canvas rendering translucent masks, SAM2 prompts, and live edits."""

	def __init__(self, parent, callbacks: Optional[dict[str, Callable]] = None):
		super().__init__(parent, style=wx.NO_BORDER)
		self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
		self.SetBackgroundColour(wx.Colour(22, 22, 26))
		self.callbacks = callbacks or {}

		self.image_key: str = ''
		self.wx_image: Optional[wx.Image] = None
		self._scaled_cache_key: Optional[tuple] = None
		self._scaled_bitmap: Optional[wx.Bitmap] = None

		self.scale: float = 1.0
		self.min_scale: float = 0.08
		self.max_scale: float = 12.0
		self.offset_x: float = 0.0
		self.offset_y: float = 0.0

		self.tool: str = TOOL_SAM_CLICK
		self.polygons: list[list[tuple[int, int]]] = []
		self.class_names: list[str] = []
		self.confidences: list[float] = []
		self.confidence_threshold: float = 0.0
		self.color_map: dict[str, tuple[int, int, int]] = {}
		self.active_class_name: str = ''
		self.show_labels: bool = True

		# Active draft state
		self.draft_polygon: list[tuple[int, int]] = []
		self.fg_points: list[tuple[int, int]] = []
		self.bg_points: list[tuple[int, int]] = []
		self.draft_box: Optional[tuple[int, int, int, int]] = None
		self.draft_mask_score: Optional[float] = None

		self.selected_poly_idx: Optional[int] = None
		self.hovered_poly_idx: Optional[int] = None
		self.hovered_vertex: Optional[tuple[int, int]] = None

		# Interaction state
		self._dragging_vertex: Optional[tuple[int, int]] = None
		self._vertex_drag_moved: bool = False
		self._dragging_box_start: Optional[tuple[int, int]] = None
		self._panning: bool = False
		self._pan_start_cursor: tuple[float, float] = (0.0, 0.0)
		self._pan_start_offset: tuple[float, float] = (0.0, 0.0)
		self._space_held: bool = False
		self._needs_initial_fit: bool = False
		self.overlay_banner: str = ''

		self.Bind(wx.EVT_PAINT, self.on_paint)
		self.Bind(wx.EVT_SIZE, self.on_size)
		self.Bind(wx.EVT_LEFT_DOWN, self.on_left_down)
		self.Bind(wx.EVT_LEFT_UP, self.on_left_up)
		self.Bind(wx.EVT_LEFT_DCLICK, self.on_left_dclick)
		self.Bind(wx.EVT_RIGHT_DOWN, self.on_right_down)
		self.Bind(wx.EVT_MIDDLE_DOWN, self.on_middle_down)
		self.Bind(wx.EVT_MIDDLE_UP, self.on_middle_up)
		self.Bind(wx.EVT_MOTION, self.on_motion)
		self.Bind(wx.EVT_MOUSEWHEEL, self.on_mousewheel)
		self.Bind(wx.EVT_ERASE_BACKGROUND, lambda e: None)

	def _emit(self, name: str, *args):
		cb = self.callbacks.get(name)
		if cb is not None:
			return cb(*args)
		return None

	def set_image(self, image_key: str, image_path: str, auto_fit: bool = True) -> None:
		self.image_key = image_key
		self.wx_image = wx.Image(image_path, wx.BITMAP_TYPE_ANY) if image_path else None
		self._scaled_cache_key = None
		self._scaled_bitmap = None
		self.selected_poly_idx = None
		self.hovered_poly_idx = None
		self.hovered_vertex = None
		self._dragging_vertex = None
		self._dragging_box_start = None
		self._needs_initial_fit = bool(auto_fit)
		if auto_fit:
			self.fit_to_view()
		self.Refresh()

	def clear_image(self, banner: str = '') -> None:
		self.image_key = ''
		self.wx_image = None
		self._scaled_cache_key = None
		self._scaled_bitmap = None
		self.overlay_banner = banner
		self.Refresh()

	def set_annotations(
		self,
		polygons: list[list[tuple[int, int]]],
		class_names: list[str],
		color_map: dict[str, tuple[int, int, int]],
		confidences: Optional[list[float]] = None,
		confidence_threshold: float = 0.0,
	) -> None:
		self.polygons = polygons
		self.class_names = class_names
		self.color_map = color_map
		self.confidences = list(confidences or [])
		self.confidence_threshold = float(confidence_threshold)
		if self.selected_poly_idx is not None and self.selected_poly_idx >= len(polygons):
			self.selected_poly_idx = None
		self.Refresh()

	def set_draft(
		self,
		polygon: list[tuple[int, int]],
		fg_points: list[tuple[int, int]],
		bg_points: list[tuple[int, int]],
		draft_box: Optional[tuple[int, int, int, int]] = None,
		score: Optional[float] = None,
	) -> None:
		self.draft_polygon = polygon
		self.fg_points = fg_points
		self.bg_points = bg_points
		self.draft_box = draft_box
		self.draft_mask_score = score
		self.Refresh()

	def set_space_pan(self, active: bool) -> None:
		self._space_held = bool(active)
		if not active:
			self._panning = False
		self._update_cursor()

	def set_tool(self, tool: str) -> None:
		self.tool = tool
		self._dragging_vertex = None
		self._dragging_box_start = None
		self._update_cursor()
		self.Refresh()

	def _update_cursor(self) -> None:
		if self._panning or self._space_held:
			self.SetCursor(wx.Cursor(wx.CURSOR_HAND))
		elif self.tool == TOOL_EDIT:
			self.SetCursor(wx.Cursor(wx.CURSOR_ARROW))
		else:
			self.SetCursor(wx.Cursor(wx.CURSOR_CROSS))

	def fit_to_view(self) -> None:
		if self.wx_image is None or not self.wx_image.IsOk():
			return
		iw, ih = self.wx_image.GetSize()
		cw, ch = self.GetClientSize()
		if iw <= 0 or ih <= 0 or cw <= 50 or ch <= 50:
			# Defer initial fit until sizer layout gives the canvas its real size
			self._needs_initial_fit = True
			return
		pad = 16
		avail_w = max(1, cw - pad * 2)
		avail_h = max(1, ch - pad * 2)
		self.scale = max(self.min_scale, min(avail_w / iw, avail_h / ih, self.max_scale))
		self.offset_x = (cw - iw * self.scale) / 2.0
		self.offset_y = (ch - ih * self.scale) / 2.0
		self._needs_initial_fit = False
		self.Refresh()

	def canvas_to_image(self, cx: float, cy: float, clamp: bool = True) -> Optional[tuple[int, int]]:
		if self.wx_image is None or self.scale <= 0:
			return None
		iw, ih = self.wx_image.GetSize()
		ix = (cx - self.offset_x) / self.scale
		iy = (cy - self.offset_y) / self.scale
		if not clamp:
			if ix < 0 or iy < 0 or ix >= iw or iy >= ih:
				return None
		ix = max(0, min(iw - 1, int(round(ix))))
		iy = max(0, min(ih - 1, int(round(iy))))
		return (ix, iy)

	def image_to_canvas(self, ix: float, iy: float) -> tuple[float, float]:
		return (ix * self.scale + self.offset_x, iy * self.scale + self.offset_y)

	def _is_visible_poly(self, idx: int) -> bool:
		if idx < len(self.confidences) and self.confidence_threshold > 0.0:
			return self.confidences[idx] >= self.confidence_threshold
		return True

	def _get_scaled_bitmap(self) -> Optional[wx.Bitmap]:
		if self.wx_image is None or not self.wx_image.IsOk():
			return None
		iw, ih = self.wx_image.GetSize()
		sw = max(1, int(round(iw * self.scale)))
		sh = max(1, int(round(ih * self.scale)))
		key = (self.image_key, sw, sh)
		if self._scaled_cache_key != key or self._scaled_bitmap is None:
			quality = wx.IMAGE_QUALITY_HIGH if self.scale < 1.5 else wx.IMAGE_QUALITY_NORMAL
			scaled = self.wx_image.Scale(sw, sh, quality)
			self._scaled_bitmap = wx.Bitmap(scaled)
			self._scaled_cache_key = key
		return self._scaled_bitmap

	def on_size(self, event):
		if self._needs_initial_fit and self.wx_image is not None:
			cw, ch = self.GetClientSize()
			if cw > 50 and ch > 50:
				self.fit_to_view()
		self.Refresh()
		event.Skip()

	def on_paint(self, event):
		dc = wx.AutoBufferedPaintDC(self)
		dc.SetBackground(wx.Brush(wx.Colour(22, 22, 26)))
		dc.Clear()

		cw, ch = self.GetClientSize()
		bmp = self._get_scaled_bitmap()
		if bmp is None:
			if self.overlay_banner:
				dc.SetTextForeground(wx.Colour(210, 215, 225))
				f = wx.Font(wx.FontInfo(18).Bold())
				dc.SetFont(f)
				tw, th = dc.GetTextExtent(self.overlay_banner)
				dc.DrawText(self.overlay_banner, max(12, (cw - tw) // 2), max(12, (ch - th) // 2))
			return

		dc.DrawBitmap(bmp, int(round(self.offset_x)), int(round(self.offset_y)), False)

		gc = wx.GraphicsContext.Create(dc)
		if gc is None:
			return

		# Subtle border around image
		iw, ih = self.wx_image.GetSize()
		gc.SetPen(wx.Pen(wx.Colour(70, 74, 82), 1))
		gc.SetBrush(wx.TRANSPARENT_BRUSH)
		gc.DrawRectangle(self.offset_x, self.offset_y, iw * self.scale, ih * self.scale)

		# Committed polygons
		for idx, poly in enumerate(self.polygons):
			if not self._is_visible_poly(idx):
				continue
			pts = normalize_open_polygon(poly)
			if len(pts) < 3:
				continue
			cname = self.class_names[idx] if idx < len(self.class_names) else ''
			r, g, b = self.color_map.get(cname, (46, 204, 113))
			is_sel = idx == self.selected_poly_idx
			is_hov = idx == self.hovered_poly_idx
			fill_alpha = 95 if is_sel else (80 if is_hov else 52)
			stroke_w = 3 if (is_sel or is_hov) else 2

			path = gc.CreatePath()
			sx, sy = self.image_to_canvas(pts[0][0], pts[0][1])
			path.MoveToPoint(sx, sy)
			for px, py in pts[1:]:
				cx, cy = self.image_to_canvas(px, py)
				path.AddLineToPoint(cx, cy)
			path.CloseSubpath()

			gc.SetBrush(wx.Brush(wx.Colour(r, g, b, fill_alpha)))
			pen_style = wx.PENSTYLE_SHORT_DASH if is_sel else wx.PENSTYLE_SOLID
			gc.SetPen(wx.Pen(wx.Colour(r, g, b, 240), stroke_w, pen_style))
			gc.DrawPath(path)

			# Vertex handles in Edit mode (or selected polygon)
			if self.tool == TOOL_EDIT and (is_sel or is_hov or self.selected_poly_idx is None):
				for vi, (px, py) in enumerate(pts):
					cx, cy = self.image_to_canvas(px, py)
					is_vhov = self.hovered_vertex == (idx, vi)
					rad = 5.5 if is_vhov else 4.0
					gc.SetBrush(wx.Brush(wx.Colour(255, 255, 255) if is_vhov else wx.Colour(r, g, b)))
					gc.SetPen(wx.Pen(wx.Colour(20, 20, 24), 1))
					gc.DrawEllipse(cx - rad, cy - rad, rad * 2, rad * 2)

			# Label pill
			if self.show_labels or is_sel or is_hov:
				xs = [p[0] for p in pts]
				ys = [p[1] for p in pts]
				lx, ly = self.image_to_canvas(min(xs), min(ys))
				label = cname
				if idx < len(self.confidences):
					label = f'{cname} {int(round(self.confidences[idx] * 100))}%'
				if label:
					font = wx.Font(wx.FontInfo(10).Bold())
					gc.SetFont(font, wx.Colour(255, 255, 255))
					tw, th = gc.GetTextExtent(label)
					pill_y = max(4.0, ly - th - 6.0)
					gc.SetBrush(wx.Brush(wx.Colour(r, g, b, 215)))
					gc.SetPen(wx.TRANSPARENT_PEN)
					gc.DrawRoundedRectangle(lx, pill_y, tw + 10, th + 4, 4)
					gc.DrawText(label, lx + 5, pill_y + 2)

		# Draft polygon / SAM2 mask preview
		if self.draft_polygon:
			dpts = normalize_open_polygon(self.draft_polygon)
			r, g, b = self.color_map.get(self.active_class_name, (0, 220, 255))
			if len(dpts) >= 2:
				path = gc.CreatePath()
				sx, sy = self.image_to_canvas(dpts[0][0], dpts[0][1])
				path.MoveToPoint(sx, sy)
				for px, py in dpts[1:]:
					cx, cy = self.image_to_canvas(px, py)
					path.AddLineToPoint(cx, cy)
				if len(dpts) >= 3:
					path.CloseSubpath()
					gc.SetBrush(wx.Brush(wx.Colour(r, g, b, 85)))
				else:
					gc.SetBrush(wx.TRANSPARENT_BRUSH)
				gc.SetPen(wx.Pen(wx.Colour(255, 255, 255, 235), 2, wx.PENSTYLE_SHORT_DASH))
				gc.DrawPath(path)

			if self.tool == TOOL_POLYGON:
				for px, py in dpts:
					cx, cy = self.image_to_canvas(px, py)
					gc.SetBrush(wx.Brush(wx.Colour(r, g, b)))
					gc.SetPen(wx.Pen(wx.Colour(255, 255, 255), 1))
					gc.DrawEllipse(cx - 4, cy - 4, 8, 8)

			if self.draft_mask_score is not None and len(dpts) >= 3:
				xs = [p[0] for p in dpts]
				ys = [p[1] for p in dpts]
				lx, ly = self.image_to_canvas(min(xs), min(ys))
				badge = f'Draft ({int(round(self.draft_mask_score * 100))}%) — Enter to commit'
				gc.SetFont(wx.Font(wx.FontInfo(10).Bold()), wx.Colour(255, 255, 255))
				tw, th = gc.GetTextExtent(badge)
				by = max(6.0, ly - th - 8.0)
				gc.SetBrush(wx.Brush(wx.Colour(25, 30, 40, 220)))
				gc.SetPen(wx.Pen(wx.Colour(r, g, b), 2))
				gc.DrawRoundedRectangle(lx, by, tw + 12, th + 5, 4)
				gc.DrawText(badge, lx + 6, by + 2.5)

		# SAM2 box prompt rectangle
		if self.draft_box is not None:
			x1, y1, x2, y2 = self.draft_box
			cx1, cy1 = self.image_to_canvas(min(x1, x2), min(y1, y2))
			cx2, cy2 = self.image_to_canvas(max(x1, x2), max(y1, y2))
			gc.SetBrush(wx.Brush(wx.Colour(0, 220, 255, 28)))
			gc.SetPen(wx.Pen(wx.Colour(0, 220, 255, 240), 2, wx.PENSTYLE_SHORT_DASH))
			gc.DrawRectangle(cx1, cy1, max(1.0, cx2 - cx1), max(1.0, cy2 - cy1))

		# Visible SAM2 prompt markers (+ green / - red)
		for px, py in self.fg_points:
			cx, cy = self.image_to_canvas(px, py)
			gc.SetBrush(wx.Brush(wx.Colour(46, 204, 113, 240)))
			gc.SetPen(wx.Pen(wx.Colour(255, 255, 255), 2))
			gc.DrawEllipse(cx - 7, cy - 7, 14, 14)
			gc.SetPen(wx.Pen(wx.Colour(255, 255, 255), 2))
			gc.StrokeLine(cx - 3.5, cy, cx + 3.5, cy)
			gc.StrokeLine(cx, cy - 3.5, cx, cy + 3.5)

		for px, py in self.bg_points:
			cx, cy = self.image_to_canvas(px, py)
			gc.SetBrush(wx.Brush(wx.Colour(231, 76, 60, 240)))
			gc.SetPen(wx.Pen(wx.Colour(255, 255, 255), 2))
			gc.DrawEllipse(cx - 7, cy - 7, 14, 14)
			gc.SetPen(wx.Pen(wx.Colour(255, 255, 255), 2))
			gc.StrokeLine(cx - 3.5, cy, cx + 3.5, cy)

		# Optional transient overlay banner (bottom-left)
		if self.overlay_banner:
			gc.SetFont(wx.Font(wx.FontInfo(11).Bold()), wx.Colour(255, 255, 255))
			tw, th = gc.GetTextExtent(self.overlay_banner)
			bx, by = 14, max(10, ch - th - 24)
			gc.SetBrush(wx.Brush(wx.Colour(28, 30, 38, 225)))
			gc.SetPen(wx.Pen(wx.Colour(80, 90, 110), 1))
			gc.DrawRoundedRectangle(bx, by, tw + 18, th + 12, 6)
			gc.DrawText(self.overlay_banner, bx + 9, by + 6)

	def on_left_down(self, event):
		self.SetFocus()
		if self.wx_image is None:
			return
		x, y = event.GetX(), event.GetY()
		if self._space_held:
			self._panning = True
			self._pan_start_cursor = (x, y)
			self._pan_start_offset = (self.offset_x, self.offset_y)
			self.CaptureMouse()
			return

		coords = self.canvas_to_image(x, y, clamp=True)
		if coords is None:
			return
		ix, iy = coords

		if self.tool == TOOL_EDIT:
			vhit = hit_test_vertex(self.polygons, ix, iy, radius_img=8.0 / max(self.scale, 0.05))
			if vhit is not None:
				pi, vi = vhit
				if event.AltDown():
					self._emit('delete_vertex', pi, vi)
					return
				self.selected_poly_idx = pi
				self._emit('begin_vertex_drag', pi)
				self._dragging_vertex = (pi, vi)
				self._vertex_drag_moved = False
				self.CaptureMouse()
				self.Refresh()
				return
			phit = hit_test_polygon(self.polygons, ix, iy)
			self.selected_poly_idx = phit
			self._emit('selection_changed', phit)
			self.Refresh()
			return

		if self.tool == TOOL_SAM_BOX:
			self._dragging_box_start = (ix, iy)
			self.draft_box = (ix, iy, ix, iy)
			self.CaptureMouse()
			self.Refresh()
			return

		if self.tool == TOOL_SAM_CLICK:
			self._emit('sam_click', ix, iy, True)
			return

		if self.tool == TOOL_POLYGON:
			self._emit('polygon_click', ix, iy)
			return

	def on_left_dclick(self, event):
		if self.wx_image is None:
			return
		coords = self.canvas_to_image(event.GetX(), event.GetY(), clamp=True)
		if coords is None:
			return
		ix, iy = coords
		if self.tool == TOOL_EDIT:
			ehit = hit_test_edge(self.polygons, ix, iy, dist_img=7.0 / max(self.scale, 0.05))
			if ehit is not None:
				pi, after_idx, pt = ehit
				self._emit('insert_vertex', pi, after_idx, pt)
		elif self.tool == TOOL_POLYGON:
			self._emit('commit_draft')

	def on_right_down(self, event):
		self.SetFocus()
		if self.wx_image is None:
			return
		coords = self.canvas_to_image(event.GetX(), event.GetY(), clamp=True)
		if coords is None:
			return
		ix, iy = coords

		if self.tool == TOOL_EDIT:
			vhit = hit_test_vertex(self.polygons, ix, iy, radius_img=8.0 / max(self.scale, 0.05))
			if vhit is not None:
				self._emit('delete_vertex', vhit[0], vhit[1])
				return
			phit = hit_test_polygon(self.polygons, ix, iy)
			if phit is not None:
				self._emit('delete_polygon', phit)
			return

		if self.draft_polygon or self.fg_points or self.draft_box is not None:
			if self.tool in (TOOL_SAM_CLICK, TOOL_SAM_BOX):
				self._emit('sam_click', ix, iy, False)
			elif self.tool == TOOL_POLYGON:
				self._emit('polygon_pop')
			return

		phit = hit_test_polygon(self.polygons, ix, iy)
		if phit is not None:
			self._emit('delete_polygon', phit)

	def on_middle_down(self, event):
		self._panning = True
		self._pan_start_cursor = (event.GetX(), event.GetY())
		self._pan_start_offset = (self.offset_x, self.offset_y)
		self.CaptureMouse()
		self._update_cursor()

	def on_middle_up(self, event):
		self._panning = False
		if self.HasCapture():
			self.ReleaseMouse()
		self._update_cursor()

	def on_motion(self, event):
		if self.wx_image is None:
			return
		x, y = event.GetX(), event.GetY()
		if self._panning and event.Dragging():
			self.offset_x = self._pan_start_offset[0] + (x - self._pan_start_cursor[0])
			self.offset_y = self._pan_start_offset[1] + (y - self._pan_start_cursor[1])
			self.Refresh()
			return

		coords = self.canvas_to_image(x, y, clamp=True)
		if coords is None:
			return
		ix, iy = coords

		if self._dragging_vertex is not None and event.Dragging():
			pi, vi = self._dragging_vertex
			if 0 <= pi < len(self.polygons) and 0 <= vi < len(self.polygons[pi]):
				if self.polygons[pi][vi] != (ix, iy):
					self._vertex_drag_moved = True
					self.polygons[pi][vi] = (ix, iy)
					self.Refresh()
			return

		if self._dragging_box_start is not None and event.Dragging():
			sx, sy = self._dragging_box_start
			self.draft_box = (sx, sy, ix, iy)
			self.Refresh()
			return

		# Hover feedback
		new_vhov = None
		if self.tool == TOOL_EDIT:
			new_vhov = hit_test_vertex(self.polygons, ix, iy, radius_img=8.0 / max(self.scale, 0.05))
		new_phov = hit_test_polygon(self.polygons, ix, iy)
		if new_vhov != self.hovered_vertex or new_phov != self.hovered_poly_idx:
			self.hovered_vertex = new_vhov
			self.hovered_poly_idx = new_phov
			self.Refresh()

	def on_left_up(self, event):
		if self._panning:
			self._panning = False
			if self.HasCapture():
				self.ReleaseMouse()
			self._update_cursor()
			return

		if self._dragging_vertex is not None:
			pi, _ = self._dragging_vertex
			moved = self._vertex_drag_moved
			self._dragging_vertex = None
			self._vertex_drag_moved = False
			if self.HasCapture():
				self.ReleaseMouse()
			self._emit('end_vertex_drag', pi, moved)
			self.Refresh()
			return

		if self._dragging_box_start is not None:
			sx, sy = self._dragging_box_start
			self._dragging_box_start = None
			if self.HasCapture():
				self.ReleaseMouse()
			coords = self.canvas_to_image(event.GetX(), event.GetY(), clamp=True)
			if coords is not None:
				ex, ey = coords
				if abs(ex - sx) >= 5 and abs(ey - sy) >= 5:
					box = (min(sx, ex), min(sy, ey), max(sx, ex), max(sy, ey))
					self.draft_box = box
					self._emit('sam_box', box)
				else:
					self.draft_box = None
			else:
				self.draft_box = None
			self.Refresh()
			return

	def on_mousewheel(self, event):
		if self.wx_image is None:
			return
		rot = event.GetWheelRotation()
		if rot == 0:
			return
		factor = 1.18 if rot > 0 else (1.0 / 1.18)
		new_scale = max(self.min_scale, min(self.max_scale, self.scale * factor))
		if abs(new_scale - self.scale) < 1e-6:
			return
		self.offset_x, self.offset_y = zoom_around_point(
			self.scale,
			new_scale,
			self.offset_x,
			self.offset_y,
			event.GetX(),
			event.GetY(),
		)
		self.scale = new_scale
		self.Refresh()
