"""Right-hand control sidebar for the unified EZannot editor."""

from __future__ import annotations

from typing import Callable, Optional

import wx

from .editor_canvas import TOOL_EDIT, TOOL_POLYGON, TOOL_SAM_BOX, TOOL_SAM_CLICK
from .project_state import ClassSpec


class EditorSidebar(wx.Panel):
	"""Compact 285px sidebar: tools, SAM2 controls, class palette (1-9), instances, AI filter, save badge."""

	def __init__(self, parent, callbacks: Optional[dict[str, Callable]] = None):
		super().__init__(parent)
		self.callbacks = callbacks or {}
		self.SetMinSize((285, -1))
		self.SetMaxSize((310, -1))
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

		# --- Classes (1-9 instant hotkeys) ---
		cls_hdr = wx.BoxSizer(wx.HORIZONTAL)
		cls_hdr.Add(self._section_label('CLASSES (1–9 HOTKEYS)'), 1, wx.ALIGN_CENTER_VERTICAL)
		btn_add_cls = wx.Button(self, label='+ Add', size=(58, 22))
		btn_add_cls.Bind(wx.EVT_BUTTON, self._on_add_class)
		cls_hdr.Add(btn_add_cls, 0, wx.ALIGN_CENTER_VERTICAL)
		root.Add(cls_hdr, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 10)

		self.class_scroll = wx.ScrolledWindow(self, style=wx.VSCROLL)
		self.class_scroll.SetScrollRate(0, 12)
		self.class_scroll.SetBackgroundColour(self._card_bg)
		self.class_scroll.SetMinSize((-1, 108))
		self.class_sizer = wx.BoxSizer(wx.VERTICAL)
		self.class_scroll.SetSizer(self.class_sizer)
		root.Add(self.class_scroll, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 6)

		# --- Instances on current image ---
		root.Add(self._section_label('OBJECTS ON THIS IMAGE'), 0, wx.LEFT | wx.TOP, 10)
		self.instance_list = wx.ListBox(self, style=wx.LB_SINGLE)
		self.instance_list.SetMinSize((-1, 100))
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
				'Enter/C: Commit draft (no popup!)\n'
				'A: Accept AI && next  •  N: No Subject\n'
				'R: Flag Review  •  ←/→: Prev / Next\n'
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
		for idx, spec in enumerate(self._classes):
			row = wx.Panel(self.class_scroll)
			is_active = spec.name == active_class
			row.SetBackgroundColour(wx.Colour(62, 74, 98) if is_active else self._card_bg)
			rs = wx.BoxSizer(wx.HORIZONTAL)

			hotkey_lbl = wx.StaticText(row, label=f'[{idx + 1}]' if idx < 9 else '   ')
			hotkey_lbl.SetForegroundColour(wx.Colour(241, 196, 15) if is_active else self._muted)
			rs.Add(hotkey_lbl, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 6)

			swatch = wx.Panel(row, size=(16, 16))
			swatch.SetBackgroundColour(wx.Colour(*spec.color))
			swatch.SetCursor(wx.Cursor(wx.CURSOR_HAND))
			swatch.Bind(wx.EVT_LEFT_DOWN, lambda e, n=spec.name: self._emit('pick_class_color', n))
			rs.Add(swatch, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT | wx.RIGHT, 6)

			cnt = counts.get(spec.name, 0)
			name_lbl = wx.StaticText(row, label=f'{spec.name} ({cnt})' if cnt else spec.name)
			name_lbl.SetForegroundColour(self._fg)
			nf = name_lbl.GetFont()
			if is_active:
				nf.SetWeight(wx.FONTWEIGHT_BOLD)
			name_lbl.SetFont(nf)
			rs.Add(name_lbl, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)

			for w in (row, hotkey_lbl, name_lbl):
				w.SetCursor(wx.Cursor(wx.CURSOR_HAND))
				w.Bind(wx.EVT_LEFT_DOWN, lambda e, n=spec.name: self._emit('class_selected', n))

			row.SetSizer(rs)
			self.class_sizer.Add(row, 0, wx.EXPAND | wx.TOP | wx.LEFT | wx.RIGHT, 3)
			self._class_rows.append(row)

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
		"""status in ('saved', 'saving', 'unsaved', 'error')."""
		mapping = {
			'saved': ('● Saved', wx.Colour(46, 204, 113)),
			'saving': ('● Saving…', wx.Colour(241, 196, 15)),
			'unsaved': ('● Unsaved', wx.Colour(230, 126, 34)),
			'error': ('● Save error', wx.Colour(231, 76, 60)),
		}
		text, color = mapping.get(status, (f'● {status}', self._fg))
		self.lbl_save_state.SetLabel(text)
		self.lbl_save_state.SetForegroundColour(color)
		self.lbl_save_state.Refresh()
