"""Right-hand control sidebar with dual-ended class count sliders and inline class editing."""

from __future__ import annotations

from typing import Callable, Optional

import wx

from .editor_canvas import TOOL_EDIT, TOOL_POLYGON, TOOL_SAM_BOX, TOOL_SAM_CLICK
from .project_state import ClassSpec


def clamp_count_range(min_val: int, max_val: Optional[int], limit: int = 10) -> tuple[int, Optional[int]]:
	"""Normalize (min_count, max_count) so 0 <= min_count <= limit and max_count is None or >= min_count."""
	lo = max(0, min(limit, int(min_val)))
	if max_val is None:
		return lo, None
	hi = max(lo, min(limit, int(max_val)))
	return lo, hi


class DualRangeSlider(wx.Panel):
	"""Two-handle horizontal range slider for per-class counts (e.g. 0 <= punch <= 1 or any)."""

	def __init__(
		self,
		parent,
		class_name: str = 'object',
		min_val: int = 0,
		max_val: Optional[int] = None,
		max_limit: int = 10,
		on_change: Optional[Callable[[int, Optional[int]], None]] = None,
	):
		super().__init__(parent, size=(-1, 52))
		self.SetMinSize((240, 52))
		self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
		self.class_name = class_name
		self.max_limit = max(1, int(max_limit))
		self._any_pos = self.max_limit + 1
		lo, hi = clamp_count_range(min_val, max_val, self.max_limit)
		self._lo = lo
		self._hi = self._any_pos if hi is None else hi
		self._dragging: Optional[str] = None
		self.on_change = on_change

		self.Bind(wx.EVT_PAINT, self.on_paint)
		self.Bind(wx.EVT_LEFT_DOWN, self.on_left_down)
		self.Bind(wx.EVT_MOTION, self.on_motion)
		self.Bind(wx.EVT_LEFT_UP, self.on_left_up)
		self.Bind(wx.EVT_SIZE, lambda e: (self.Refresh(), e.Skip()))

	def get_range(self) -> tuple[int, Optional[int]]:
		return self._lo, (None if self._hi >= self._any_pos else self._hi)

	def set_range(self, min_val: int, max_val: Optional[int]) -> None:
		lo, hi = clamp_count_range(min_val, max_val, self.max_limit)
		self._lo = lo
		self._hi = self._any_pos if hi is None else hi
		self.Refresh()

	def _track_bounds(self) -> tuple[int, int, int]:
		w, _ = self.GetClientSize()
		pad = 14
		return pad, max(pad + 10, w - pad), 34

	def _val_to_x(self, val: int) -> float:
		x0, x1, _ = self._track_bounds()
		frac = val / float(self._any_pos)
		return x0 + frac * (x1 - x0)

	def _x_to_val(self, x: float) -> int:
		x0, x1, _ = self._track_bounds()
		frac = max(0.0, min(1.0, (x - x0) / float(max(1, x1 - x0))))
		return int(round(frac * self._any_pos))

	def _format_label(self) -> str:
		hi_txt = 'any' if self._hi >= self._any_pos else str(self._hi)
		return f'{self._lo} <= {self.class_name} <= {hi_txt}'

	def on_paint(self, event):
		dc = wx.AutoBufferedPaintDC(self)
		bg = self.GetParent().GetBackgroundColour()
		if not bg.IsOk():
			bg = wx.Colour(44, 47, 56)
		dc.SetBackground(wx.Brush(bg))
		dc.Clear()

		gc = wx.GraphicsContext.Create(dc)
		if gc is None:
			return
		x0, x1, ty = self._track_bounds()

		fg = wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT)
		gc.SetFont(wx.Font(wx.FontInfo(11).Bold()), fg)
		lbl = self._format_label()
		tw, _ = gc.GetTextExtent(lbl)
		w, _ = self.GetClientSize()
		gc.DrawText(lbl, max(4, (w - tw) / 2.0), 4)

		# Inactive track
		gc.SetPen(wx.TRANSPARENT_PEN)
		gc.SetBrush(wx.Brush(wx.Colour(95, 100, 112)))
		gc.DrawRoundedRectangle(x0, ty - 3, x1 - x0, 6, 3)

		# Active range bar
		lx = self._val_to_x(self._lo)
		hx = self._val_to_x(self._hi)
		gc.SetBrush(wx.Brush(wx.Colour(46, 204, 113)))
		gc.DrawRoundedRectangle(lx, ty - 3, max(4.0, hx - lx), 6, 3)

		# Handles
		for handle_x, is_active in ((lx, self._dragging == 'lo'), (hx, self._dragging == 'hi')):
			rad = 8 if is_active else 7
			gc.SetBrush(wx.Brush(wx.Colour(255, 255, 255)))
			gc.SetPen(wx.Pen(wx.Colour(46, 204, 113), 2))
			gc.DrawEllipse(handle_x - rad, ty - rad, rad * 2, rad * 2)

	def on_left_down(self, event):
		x = event.GetX()
		lx = self._val_to_x(self._lo)
		hx = self._val_to_x(self._hi)
		if abs(x - lx) <= abs(x - hx):
			self._dragging = 'lo'
		else:
			self._dragging = 'hi'
		self.CaptureMouse()
		self._update_from_x(x)

	def on_motion(self, event):
		if self._dragging and event.Dragging():
			self._update_from_x(event.GetX())

	def on_left_up(self, event):
		self._dragging = None
		if self.HasCapture():
			self.ReleaseMouse()
		self.Refresh()

	def _update_from_x(self, x: float) -> None:
		val = self._x_to_val(x)
		old = (self._lo, self._hi)
		if self._dragging == 'lo':
			self._lo = max(0, min(self.max_limit, val))
			if self._lo > self._hi:
				self._hi = self._lo
		elif self._dragging == 'hi':
			self._hi = max(self._lo, min(self._any_pos, val))
		if (self._lo, self._hi) != old and self.on_change is not None:
			self.on_change(*self.get_range())
		self.Refresh()


class ClassEditDialog(wx.Dialog):
	"""Edit a class's name, color, expected count per image (dual slider), or delete it."""

	def __init__(self, parent, class_spec: ClassSpec, can_delete: bool = True, has_trained_model: bool = False):
		super().__init__(parent, title=f'Edit Class: {class_spec.name}', size=(400, 310))
		self.class_spec = class_spec
		self.action: str = 'cancel'
		self.new_name: str = class_spec.name
		self.new_color: tuple[int, int, int] = class_spec.color
		self.new_min_count: int = class_spec.min_count
		self.new_max_count: Optional[int] = class_spec.max_count

		root = wx.BoxSizer(wx.VERTICAL)

		grid = wx.FlexGridSizer(cols=2, hgap=10, vgap=10)
		grid.AddGrowableCol(1, 1)

		grid.Add(wx.StaticText(self, label='Name:'), 0, wx.ALIGN_CENTER_VERTICAL)
		self.txt_name = wx.TextCtrl(self, value=class_spec.name)
		self.txt_name.Bind(wx.EVT_TEXT, self._on_name_typed)
		grid.Add(self.txt_name, 1, wx.EXPAND)

		grid.Add(wx.StaticText(self, label='Color:'), 0, wx.ALIGN_CENTER_VERTICAL)
		self.color_picker = wx.ColourPickerCtrl(self, colour=wx.Colour(*class_spec.color))
		grid.Add(self.color_picker, 0)
		root.Add(grid, 0, wx.EXPAND | wx.ALL, 14)

		root.Add(wx.StaticText(self, label='Expected count per image:'), 0, wx.LEFT | wx.RIGHT, 14)
		self.range_slider = DualRangeSlider(
			self,
			class_name=class_spec.name,
			min_val=class_spec.min_count,
			max_val=class_spec.max_count,
			max_limit=10,
		)
		root.Add(self.range_slider, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 14)

		if has_trained_model:
			note = wx.StaticText(
				self,
				label='Note: existing trained models keep their old class list until you train a new round.',
			)
			note.Wrap(360)
			f = note.GetFont()
			f.SetPointSize(max(9, f.GetPointSize() - 1))
			note.SetFont(f)
			note.SetForegroundColour(wx.Colour(230, 170, 60))
			root.Add(note, 0, wx.LEFT | wx.RIGHT | wx.TOP, 14)

		root.AddStretchSpacer(1)

		btns = wx.BoxSizer(wx.HORIZONTAL)
		self.btn_delete = wx.Button(self, label='Delete Class')
		self.btn_delete.Enable(can_delete)
		self.btn_delete.Bind(wx.EVT_BUTTON, self._on_delete)
		btns.Add(self.btn_delete, 0)
		btns.AddStretchSpacer(1)
		btn_save = wx.Button(self, wx.ID_OK, label='Save')
		btn_save.Bind(wx.EVT_BUTTON, self._on_save)
		btns.Add(btn_save, 0, wx.RIGHT, 8)
		btns.Add(wx.Button(self, wx.ID_CANCEL, label='Cancel'), 0)
		root.Add(btns, 0, wx.EXPAND | wx.ALL, 14)

		self.SetSizer(root)
		self.CentreOnParent()

	def _on_name_typed(self, event):
		self.range_slider.class_name = self.txt_name.GetValue().strip() or 'object'
		self.range_slider.Refresh()

	def _on_save(self, event):
		name = self.txt_name.GetValue().strip()
		if not name:
			wx.MessageBox('Class name cannot be empty.', 'Invalid Name', wx.OK | wx.ICON_WARNING)
			return
		r, g, b, _ = self.color_picker.GetColour()
		lo, hi = self.range_slider.get_range()
		self.new_name = name
		self.new_color = (int(r), int(g), int(b))
		self.new_min_count = lo
		self.new_max_count = hi
		self.action = 'save'
		self.EndModal(wx.ID_OK)

	def _on_delete(self, event):
		self.action = 'delete'
		self.EndModal(wx.ID_OK)


class EditorSidebar(wx.Panel):
	"""Compact 290px sidebar: tools, SAM2 controls, editable class palette, instances, AI filter, save badge."""

	def __init__(self, parent, callbacks: Optional[dict[str, Callable]] = None):
		super().__init__(parent)
		self.callbacks = callbacks or {}
		self.SetMinSize((290, -1))
		self.SetMaxSize((320, -1))
		self.SetBackgroundColour(wx.Colour(34, 36, 42))

		self._fg = wx.Colour(232, 236, 242)
		self._muted = wx.Colour(160, 168, 182)
		self._card_bg = wx.Colour(44, 47, 56)

		self._tool_buttons: dict[str, wx.ToggleButton] = {}
		self._class_rows: list[wx.Panel] = []
		self._active_class = ''
		self._classes: list[ClassSpec] = []

		self._build_ui()

	def _emit(self, name: str, *args):
		cb = self.callbacks.get(name)
		if cb is not None:
			return cb(*args)
		return None

	def _section_label(self, text: str) -> wx.StaticText:
		lbl = wx.StaticText(self, label=text)
		f = lbl.GetFont()
		f.SetPointSize(max(9, f.GetPointSize() - 1))
		f.SetWeight(wx.FONTWEIGHT_BOLD)
		lbl.SetFont(f)
		lbl.SetForegroundColour(self._muted)
		return lbl

	def _build_ui(self) -> None:
		root = wx.BoxSizer(wx.VERTICAL)

		# --- Tools ---
		root.Add(self._section_label('TOOLS'), 0, wx.LEFT | wx.TOP, 10)
		tool_grid = wx.GridSizer(2, 2, 5, 5)
		specs = [
			(TOOL_SAM_CLICK, 'SAM2 Click (S)'),
			(TOOL_SAM_BOX, 'SAM2 Box (B)'),
			(TOOL_POLYGON, 'Polygon (P)'),
			(TOOL_EDIT, 'Edit Pts (V)'),
		]
		for tool_id, label in specs:
			btn = wx.ToggleButton(self, label=label, size=(-1, 30))
			btn.Bind(wx.EVT_TOGGLEBUTTON, lambda e, t=tool_id: self._on_tool_btn(t))
			tool_grid.Add(btn, 0, wx.EXPAND)
			self._tool_buttons[tool_id] = btn
		root.Add(tool_grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

		# --- SAM2 Status ---
		sam_box = wx.Panel(self)
		sam_box.SetBackgroundColour(self._card_bg)
		sam_s = wx.BoxSizer(wx.VERTICAL)
		sam_row = wx.BoxSizer(wx.HORIZONTAL)
		self.lbl_sam_status = wx.StaticText(sam_box, label='SAM2: Not loaded')
		self.lbl_sam_status.SetForegroundColour(self._fg)
		self.btn_sam_toggle = wx.Button(sam_box, label='Load', size=(68, 24))
		self.btn_sam_toggle.Bind(wx.EVT_BUTTON, lambda e: self._emit('toggle_sam2'))
		sam_row.Add(self.lbl_sam_status, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
		sam_row.Add(self.btn_sam_toggle, 0, wx.ALIGN_CENTER_VERTICAL)
		sam_s.Add(sam_row, 0, wx.EXPAND | wx.ALL, 6)

		eps_row = wx.BoxSizer(wx.HORIZONTAL)
		self.lbl_simplify = wx.StaticText(sam_box, label='Smoothness ([ / ]): 0.005')
		self.lbl_simplify.SetForegroundColour(self._muted)
		f_sm = self.lbl_simplify.GetFont()
		f_sm.SetPointSize(max(9, f_sm.GetPointSize() - 1))
		self.lbl_simplify.SetFont(f_sm)
		eps_row.Add(self.lbl_simplify, 1, wx.ALIGN_CENTER_VERTICAL)
		sam_s.Add(eps_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 6)
		sam_box.SetSizer(sam_s)
		root.Add(sam_box, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

		# --- Classes (1-9 instant hotkeys + inline Edit) ---
		cls_hdr = wx.BoxSizer(wx.HORIZONTAL)
		cls_hdr.Add(self._section_label('CLASSES (1-9)'), 1, wx.ALIGN_CENTER_VERTICAL)
		btn_add_cls = wx.Button(self, label='+ Add', size=(58, 22))
		btn_add_cls.Bind(wx.EVT_BUTTON, self._on_add_class)
		cls_hdr.Add(btn_add_cls, 0, wx.ALIGN_CENTER_VERTICAL)
		root.Add(cls_hdr, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)

		self.class_scroll = wx.ScrolledWindow(self, style=wx.VSCROLL)
		self.class_scroll.SetScrollRate(0, 12)
		self.class_scroll.SetBackgroundColour(self._card_bg)
		self.class_scroll.SetMinSize((-1, 112))
		self.class_sizer = wx.BoxSizer(wx.VERTICAL)
		self.class_scroll.SetSizer(self.class_sizer)
		root.Add(self.class_scroll, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 6)

		# --- Instances on current image ---
		root.Add(self._section_label('OBJECTS ON THIS IMAGE'), 0, wx.LEFT | wx.TOP, 10)
		self.lbl_count_warn = wx.StaticText(self, label='')
		self.lbl_count_warn.SetForegroundColour(wx.Colour(241, 196, 15))
		wf = self.lbl_count_warn.GetFont()
		wf.SetPointSize(max(9, wf.GetPointSize() - 1))
		self.lbl_count_warn.SetFont(wf)
		self.lbl_count_warn.Hide()
		root.Add(self.lbl_count_warn, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 4)

		self.instance_list = wx.ListBox(self, style=wx.LB_SINGLE)
		self.instance_list.SetMinSize((-1, 96))
		self.instance_list.Bind(wx.EVT_LISTBOX, self._on_instance_select)
		root.Add(self.instance_list, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 6)

		inst_btns = wx.BoxSizer(wx.HORIZONTAL)
		self.btn_reclass = wx.Button(self, label='Assign Active Class', size=(-1, 26))
		self.btn_reclass.Bind(wx.EVT_BUTTON, lambda e: self._emit('reclass_selected'))
		self.btn_del_inst = wx.Button(self, label='Delete', size=(72, 26))
		self.btn_del_inst.Bind(wx.EVT_BUTTON, lambda e: self._emit('delete_selected'))
		inst_btns.Add(self.btn_reclass, 1, wx.RIGHT, 5)
		inst_btns.Add(self.btn_del_inst, 0)
		root.Add(inst_btns, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 5)

		# --- AI confidence threshold slider ---
		self.ai_panel = wx.Panel(self)
		self.ai_panel.SetBackgroundColour(self._card_bg)
		ai_s = wx.BoxSizer(wx.VERTICAL)
		ai_hdr = wx.BoxSizer(wx.HORIZONTAL)
		lbl_ai = wx.StaticText(self.ai_panel, label='AI Confidence Filter')
		lbl_ai.SetForegroundColour(self._fg)
		self.lbl_conf_val = wx.StaticText(self.ai_panel, label='0%')
		self.lbl_conf_val.SetForegroundColour(wx.Colour(241, 196, 15))
		ai_hdr.Add(lbl_ai, 1, wx.ALIGN_CENTER_VERTICAL)
		ai_hdr.Add(self.lbl_conf_val, 0, wx.ALIGN_CENTER_VERTICAL)
		ai_s.Add(ai_hdr, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 6)

		self.conf_slider = wx.Slider(self.ai_panel, value=0, minValue=0, maxValue=99, style=wx.SL_HORIZONTAL)
		self.conf_slider.Bind(wx.EVT_SLIDER, self._on_conf_slider)
		ai_s.Add(self.conf_slider, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 4)
		self.ai_panel.SetSizer(ai_s)
		root.Add(self.ai_panel, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

		# --- Shortcut cheat sheet ---
		tips = wx.StaticText(
			self,
			label=(
				'Enter/C: Commit draft\n'
				'A: Accept AI && next  •  N: No Subject\n'
				'R: Review  •  Left/Right: Prev / Next\n'
				'Ctrl+Z/Y: Undo/Redo  •  Ctrl+C/V: Copy\n'
				'Wheel: Zoom  •  Space+Drag: Pan  •  ?: Help'
			),
		)
		f_tips = tips.GetFont()
		f_tips.SetPointSize(max(9, f_tips.GetPointSize() - 2))
		tips.SetFont(f_tips)
		tips.SetForegroundColour(self._muted)
		root.Add(tips, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)

		# --- Save-state footer ---
		save_bar = wx.BoxSizer(wx.HORIZONTAL)
		self.lbl_save_state = wx.StaticText(self, label='● Saved')
		self.lbl_save_state.SetForegroundColour(wx.Colour(46, 204, 113))
		sf = self.lbl_save_state.GetFont()
		sf.SetWeight(wx.FONTWEIGHT_BOLD)
		self.lbl_save_state.SetFont(sf)
		btn_save = wx.Button(self, label='Save (Ctrl+S)', size=(100, 26))
		btn_save.Bind(wx.EVT_BUTTON, lambda e: self._emit('save_now'))
		save_bar.Add(self.lbl_save_state, 1, wx.ALIGN_CENTER_VERTICAL)
		save_bar.Add(btn_save, 0, wx.ALIGN_CENTER_VERTICAL)
		root.Add(save_bar, 0, wx.EXPAND | wx.ALL, 10)

		self.SetSizer(root)
		self.set_tool(TOOL_SAM_CLICK)

	def _on_tool_btn(self, tool_id: str) -> None:
		self.set_tool(tool_id)
		self._emit('tool_changed', tool_id)

	def set_tool(self, tool_id: str) -> None:
		for tid, btn in self._tool_buttons.items():
			btn.SetValue(tid == tool_id)

	def set_sam2_status(self, text: str, loaded: bool, enabled: bool = True) -> None:
		self.lbl_sam_status.SetLabel(text)
		self.lbl_sam_status.SetForegroundColour(wx.Colour(46, 204, 113) if loaded else self._muted)
		self.btn_sam_toggle.SetLabel('Unload' if loaded else 'Load')
		self.btn_sam_toggle.Enable(enabled)
		self.Layout()

	def set_epsilon_ratio(self, eps: float) -> None:
		self.lbl_simplify.SetLabel(f'Smoothness ([ / ]): {eps:.4f}')

	def set_classes(self, classes: list[ClassSpec], active_class: str, per_class_counts: Optional[dict[str, int]] = None) -> None:
		self._classes = list(classes)
		self._active_class = active_class
		counts = per_class_counts or {}

		self.class_sizer.Clear(delete_windows=True)
		self._class_rows.clear()
		warnings = []
		for idx, spec in enumerate(self._classes):
			row = wx.Panel(self.class_scroll)
			is_active = spec.name == active_class
			row.SetBackgroundColour(wx.Colour(62, 74, 98) if is_active else self._card_bg)
			rs = wx.BoxSizer(wx.HORIZONTAL)

			hotkey_lbl = wx.StaticText(row, label=f'[{idx + 1}]' if idx < 9 else '   ')
			hotkey_lbl.SetForegroundColour(wx.Colour(241, 196, 15) if is_active else self._muted)
			rs.Add(hotkey_lbl, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 5)

			swatch = wx.Panel(row, size=(14, 14))
			swatch.SetBackgroundColour(wx.Colour(*spec.color))
			swatch.SetCursor(wx.Cursor(wx.CURSOR_HAND))
			swatch.Bind(wx.EVT_LEFT_DOWN, lambda e, n=spec.name: self._emit('pick_class_color', n))
			rs.Add(swatch, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT | wx.RIGHT, 5)

			cnt = counts.get(spec.name, 0)
			rtag = spec.count_range_label()
			label = spec.name
			if cnt:
				label += f' ({cnt})'
			if rtag:
				label += f' [{rtag}]'
			name_lbl = wx.StaticText(row, label=label, style=wx.ST_ELLIPSIZE_END)
			name_lbl.SetForegroundColour(self._fg)
			nf = name_lbl.GetFont()
			if is_active:
				nf.SetWeight(wx.FONTWEIGHT_BOLD)
			name_lbl.SetFont(nf)
			rs.Add(name_lbl, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)

			btn_edit = wx.Button(row, label='✎', size=(26, 20), style=wx.BU_EXACTFIT)
			btn_edit.Bind(wx.EVT_BUTTON, lambda e, n=spec.name: self._emit('edit_class', n))
			wx.Button.SetToolTip(btn_edit, f'Edit, rename, set count limits, or delete "{spec.name}"')
			rs.Add(btn_edit, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 3)

			for w in (row, hotkey_lbl, name_lbl):
				w.SetCursor(wx.Cursor(wx.CURSOR_HAND))
				w.Bind(wx.EVT_LEFT_DOWN, lambda e, n=spec.name: self._emit('class_selected', n))
				w.Bind(wx.EVT_RIGHT_DOWN, lambda e, n=spec.name: self._emit('edit_class', n))

			row.SetSizer(rs)
			self.class_sizer.Add(row, 0, wx.EXPAND | wx.TOP | wx.LEFT | wx.RIGHT, 3)
			self._class_rows.append(row)

			# Check count constraint warning when frame has annotations
			if counts:
				if cnt < spec.min_count:
					warnings.append(f'{spec.name}: {cnt} (expected {rtag})')
				elif spec.max_count is not None and cnt > spec.max_count:
					warnings.append(f'{spec.name}: {cnt} (max {spec.max_count})')

		if warnings:
			self.lbl_count_warn.SetLabel('Count limit: ' + ', '.join(warnings))
			self.lbl_count_warn.Show()
		else:
			self.lbl_count_warn.SetLabel('')
			self.lbl_count_warn.Hide()

		self.class_scroll.FitInside()
		self.class_scroll.Layout()
		self.Layout()

	def _on_add_class(self, event) -> None:
		dlg = wx.TextEntryDialog(self, 'Enter new class name:', 'Add Class')
		if dlg.ShowModal() == wx.ID_OK:
			val = dlg.GetValue().strip()
			if val:
				self._emit('add_class', val)
		dlg.Destroy()

	def set_instances(self, class_names: list[str], confidences: Optional[list[float]] = None, selected_idx: Optional[int] = None) -> None:
		self.instance_list.Clear()
		confs = confidences or []
		for i, cname in enumerate(class_names):
			if i < len(confs):
				self.instance_list.Append(f'#{i + 1}  {cname}  ({int(round(confs[i] * 100))}%)')
			else:
				self.instance_list.Append(f'#{i + 1}  {cname}')
		if selected_idx is not None and 0 <= selected_idx < len(class_names):
			self.instance_list.SetSelection(selected_idx)
		has_sel = selected_idx is not None and 0 <= selected_idx < len(class_names)
		self.btn_reclass.Enable(has_sel)
		self.btn_del_inst.Enable(has_sel)

	def _on_instance_select(self, event) -> None:
		sel = self.instance_list.GetSelection()
		idx = None if sel == wx.NOT_FOUND else sel
		self.btn_reclass.Enable(idx is not None)
		self.btn_del_inst.Enable(idx is not None)
		self._emit('instance_selected', idx)

	def set_ai_confidence(self, threshold: float, has_ai_scores: bool) -> None:
		pct = max(0, min(99, int(round(threshold * 100))))
		self.conf_slider.SetValue(pct)
		self.lbl_conf_val.SetLabel(f'{pct}%')
		self.conf_slider.Enable(has_ai_scores)
		self.ai_panel.Show(True)

	def _on_conf_slider(self, event) -> None:
		pct = self.conf_slider.GetValue()
		self.lbl_conf_val.SetLabel(f'{pct}%')
		self._emit('confidence_changed', pct / 100.0)

	def set_save_state(self, status: str) -> None:
		mapping = {
			'saved': ('● Saved', wx.Colour(46, 204, 113)),
			'saving': ('● Saving...', wx.Colour(241, 196, 15)),
			'unsaved': ('● Unsaved', wx.Colour(230, 126, 34)),
			'error': ('● Save error', wx.Colour(231, 76, 60)),
		}
		text, color = mapping.get(status, (f'● {status}', self._fg))
		self.lbl_save_state.SetLabel(text)
		self.lbl_save_state.SetForegroundColour(color)
		self.lbl_save_state.Refresh()
