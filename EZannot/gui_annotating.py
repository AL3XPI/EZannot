"""Unified high-speed AI-assisted annotation workspace for EZannot."""

from __future__ import annotations

import copy
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
import wx
from screeninfo import get_monitors

from .annotator import AutoAnnotation
from .diversity import compute_diverse_order, natural_sort_key
from .editor_canvas import (
	TOOL_EDIT,
	TOOL_POLYGON,
	TOOL_SAM_BOX,
	TOOL_SAM_CLICK,
	AnnotationCanvas,
)
from .editor_history import (
	HistoryAction,
	UndoRedoStack,
	apply_image_payload,
	snapshot_image_payload,
)
from .editor_sidebar import ClassEditDialog, EditorSidebar
from .gui_merge import PanelLv2_MergeDatasets
from .project_state import (
	DRAFT_ANNOTATIONS_FILENAME,
	PROJECT_FILENAME,
	STATUS_AI_SUGGESTED,
	STATUS_ANNOTATED,
	STATUS_LABELS,
	STATUS_NO_SUBJECT,
	STATUS_PENDING,
	STATUS_REVIEW,
	VALID_STATUSES,
	ImageState,
	ProjectState,
	RecentProjectsStore,
	discover_sam2_models,
	is_valid_sam2_checkpoint,
	project_exists,
	reconcile_images,
	reset_project_folder,
	utc_now_iso,
)
from .sam2_service import SAM2Service
from .tools import (
	compute_device,
	export_coco_dataset,
	image_sampler_directory_stats,
	normalize_open_polygon,
	sample_from_pool,
)

the_absolute_current_path = str(Path(__file__).resolve().parent)

QUEUE_ORDER = (
	STATUS_PENDING,
	STATUS_AI_SUGGESTED,
	STATUS_ANNOTATED,
	STATUS_REVIEW,
	STATUS_NO_SUBJECT,
)

SORT_DIVERSE = 'diverse'
SORT_FILENAME = 'filename'
SORT_RECENT = 'recent'
SORT_LOW_CONF = 'low_conf'
SORT_HIGH_CONF = 'high_conf'

SORT_CHOICES = [
	(SORT_DIVERSE, 'Sort: Diverse First'),
	(SORT_FILENAME, 'Sort: Filename (Natural)'),
	(SORT_RECENT, 'Sort: Recently Edited (newest first)'),
	(SORT_LOW_CONF, 'Sort: Lowest Conf'),
	(SORT_HIGH_CONF, 'Sort: Highest Conf'),
]

FILENAME_INFO_TEXT = (
	'If you are using images exported by LabGym, filenames look like:\n'
	'\n'
	'  trial01_2000.jpg\n'
	'  │       │\n'
	'  │       └─ frame number (count within the generation window)\n'
	'  └─ video name\n'
	'\n'
	'Most users generate frames from the beginning of the video to the end.\n'
	'In that case, start time is 0 and you can convert frame to time with:\n'
	'\n'
	'  time (seconds) ≈ frame ÷ fps\n'
	'\n'
	'Example (from the start, 30 fps): trial01_2000.jpg → about 66.7 s.\n'
	'\n'
	'If generation did not start at the beginning of the video, add the\n'
	'LabGym start time:\n'
	'\n'
	'  time (seconds) ≈ start_t + (frame ÷ fps)\n'
	'\n'
	'EZannot may append tags after the frame number:\n'
	'  • augmentation: _rot…, _flph/_flpv, _brih/_bril, _exph/_expl, _blur\n'
	'  • measurement: _annotated\n'
	'  • tiles: _x_y\n'
)

MANUAL_ANNOTATION_HELP_TEXT = (
	'AUTO-SAVE & RECOVERY\n'
	'Every edit, status change, and navigation auto-saves to\n'
	'.ezannot_project.json and .ezannot_draft_annotations.json.\n'
	'Close anytime and click Resume on the Welcome tab to continue!\n'
	'\nTOOLS\n'
	'• S - SAM2 Click: Left-click (+ include), Right-click (- exclude)\n'
	'• B - SAM2 Box: Drag a bounding box for 1-gesture segmentation\n'
	'• P - Manual Polygon: Left-click corners, Right-click undo, Double-click finish\n'
	'• V / Shift - Edit Vertices: Drag points live, Double-click edge to add, Alt/Right-click point to delete\n'
	'\nINSTANT LABELING (NO POPUPS)\n'
	'• 1–9: Switch active class (or reclassify the selected object)\n'
	'• Enter / C: Commit draft polygon immediately using active class\n'
	'• Esc: Cancel current draft or clear selection\n'
	'• [ / ]: Adjust SAM2 polygon smoothness\n'
	'\nQUEUES & FLYWHEEL REVIEW\n'
	'• Pending: Unlabeled images ready to annotate or Auto-Annotate\n'
	'• AI-Suggested: Model predictions awaiting verification\n'
	'• Annotated: Verified labeled images (supports ⚙ per-class count filter)\n'
	'• Review: Flagged for a later fix pass (persisted across sessions!)\n'
	'• No Subject: Confirmed empty/negative frames (saved for hard-negative training)\n'
	'\nWORKFLOW SHORTCUTS\n'
	'• A: Accept AI-Suggested image (keeps visible objects above slider) & Next\n'
	'• N: Mark No Subject & Next\n'
	'• R: Toggle Review flag (Shift+R marks Review Done)\n'
	'• ← / → (or Q / E): Prev / Next in active queue\n'
	'• Ctrl/Cmd+Z: Undo (undoes last SAM2 point first while drafting)\n'
	'• Ctrl/Cmd+Shift+Z or Ctrl+Y: Redo\n'
	'• Ctrl/Cmd+C / V: Copy / Paste polygons across consecutive frames\n'
	'• Ctrl/Cmd+S: Force immediate save\n'
	'• Mouse wheel: Zoom to cursor  •  Space+Drag / Middle-Drag: Pan  •  0: Fit\n'
	'• L: Toggle class labels overlay\n'
)


def _find_pt_yaml(folder: str) -> tuple[Optional[str], Optional[str]]:
	if not folder or not os.path.isdir(folder):
		return None, None
	pt_p = None
	yaml_p = None
	for name in sorted(os.listdir(folder)):
		if name.startswith('.'):
			continue
		full = os.path.join(folder, name)
		if not os.path.isfile(full):
			continue
		if name.endswith('.pt') and pt_p is None:
			pt_p = full
		elif name.endswith('.yaml') and yaml_p is None:
			yaml_p = full
	return pt_p, yaml_p


def matches_class_count_filter(class_names: list[str], filters: dict) -> bool:
	"""Return True if an image's class_names satisfy all active count constraints (AND)."""
	if not filters:
		return True
	counts: dict[str, int] = {}
	for cname in class_names:
		counts[cname] = counts.get(cname, 0) + 1
	for cname, rule in filters.items():
		have = counts.get(cname, 0)
		if isinstance(rule, tuple):
			lo, hi = rule
			if lo is not None and have < lo:
				return False
			if hi is not None and have > hi:
				return False
		else:
			if have != int(rule):
				return False
	return True


def sort_queue_paths(
	paths: list[str],
	image_states: dict[str, ImageState],
	sort_mode: str = SORT_FILENAME,
	diverse_rank: Optional[dict[str, int]] = None,
) -> list[str]:
	"""Sort queue paths by visual diversity, natural filename, recency, or confidence."""
	if sort_mode == SORT_DIVERSE:
		if diverse_rank:
			return sorted(
				paths,
				key=lambda p: (diverse_rank.get(os.path.basename(p), 10**9), natural_sort_key(p)),
			)
		return sorted(paths, key=natural_sort_key)

	if sort_mode == SORT_FILENAME:
		return sorted(paths, key=natural_sort_key)

	if sort_mode == SORT_RECENT:
		with_ts = []
		without_ts = []
		for p in paths:
			name = os.path.basename(p)
			st = image_states.get(name)
			ts = (st.updated_at or '') if st is not None else ''
			if ts:
				with_ts.append((ts, p))
			else:
				without_ts.append(p)
		with_ts.sort(key=lambda item: item[0], reverse=True)
		without_ts.sort(key=natural_sort_key)
		return [p for _, p in with_ts] + without_ts

	def conf_key(path: str):
		name = os.path.basename(path)
		st = image_states.get(name)
		min_c = st.min_confidence() if st is not None else None
		if sort_mode == SORT_LOW_CONF:
			# Lowest confidence first; empty/no-score images at end
			return (1 if min_c is None else 0, min_c if min_c is not None else 2.0, natural_sort_key(name))
		if sort_mode == SORT_HIGH_CONF:
			# Highest confidence first; empty/no-score images at end
			return (1 if min_c is None else 0, -(min_c if min_c is not None else -1.0), natural_sort_key(name))
		return (0, 0.0, natural_sort_key(name))

	return sorted(paths, key=conf_key)


def filter_predictions_by_threshold(
	polygons: list,
	class_names: list[str],
	confidences: list[float],
	threshold: float,
) -> tuple[list, list[str], list[float]]:
	"""Filter polygons/classes/confidences keeping items >= threshold (items without scores are kept)."""
	if threshold <= 0.0 or not confidences:
		return list(polygons), list(class_names), list(confidences)
	kept_p, kept_c, kept_s = [], [], []
	for i, (poly, cname) in enumerate(zip(polygons, class_names)):
		if i < len(confidences):
			if confidences[i] < threshold:
				continue
			kept_s.append(confidences[i])
		kept_p.append(poly)
		kept_c.append(cname)
	return kept_p, kept_c, kept_s


def show_manual_annotation_help(parent):
	dialog = wx.Dialog(parent, title='EZannot Quick Guide & Shortcuts', size=(520, 560))
	sizer = wx.BoxSizer(wx.VERTICAL)
	text = wx.TextCtrl(
		dialog,
		value=MANUAL_ANNOTATION_HELP_TEXT,
		style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_WORDWRAP | wx.BORDER_NONE,
	)
	text.SetBackgroundColour(dialog.GetBackgroundColour())
	sizer.Add(text, 1, wx.EXPAND | wx.ALL, 12)
	ok_button = wx.Button(dialog, wx.ID_OK, label='OK')
	sizer.Add(ok_button, 0, wx.ALIGN_RIGHT | wx.RIGHT | wx.BOTTOM, 12)
	dialog.SetSizer(sizer)
	dialog.CentreOnParent()
	dialog.ShowModal()
	dialog.Destroy()


class ColorPicker(wx.Dialog):

	def __init__(self, parent, title, name_and_color):
		super().__init__(parent=parent, title=title, size=(220, 160))
		self.name_and_color = name_and_color
		hex_or_rgb = self.name_and_color[1]
		if isinstance(hex_or_rgb, str):
			h = hex_or_rgb.lstrip('#')
			color = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
		else:
			color = tuple(hex_or_rgb[:3])
		boxsizer = wx.BoxSizer(wx.VERTICAL)
		self.color_picker = wx.ColourPickerCtrl(self, colour=wx.Colour(*color))
		button = wx.Button(self, wx.ID_OK, label='Apply')
		boxsizer.Add(self.color_picker, 0, wx.ALL | wx.CENTER, 16)
		boxsizer.Add(button, 0, wx.ALL | wx.CENTER, 10)
		self.SetSizer(boxsizer)


class MiniSwitch(wx.Panel):
	"""Compact on/off switch control."""

	def __init__(self, parent, value=False, size=(36, 20)):
		super().__init__(parent, size=size)
		self._value = bool(value)
		self._enabled = True
		self.SetMinSize(size)
		self.SetBackgroundStyle(wx.BG_STYLE_PAINT)
		self.Bind(wx.EVT_PAINT, self.on_paint)
		self.Bind(wx.EVT_LEFT_DOWN, self.on_click)
		self.Bind(wx.EVT_SIZE, lambda e: (self.Refresh(), e.Skip()))

	def GetValue(self):
		return self._value

	def SetValue(self, value):
		self._value = bool(value)
		self.Refresh()

	def Enable(self, enable=True):
		self._enabled = bool(enable)
		super().Enable(enable)
		self.Refresh()

	def on_click(self, event):
		if not self._enabled:
			return
		self._value = not self._value
		self.Refresh()
		evt = wx.CommandEvent(wx.wxEVT_COMMAND_CHECKBOX_CLICKED, self.GetId())
		evt.SetEventObject(self)
		evt.SetInt(int(self._value))
		self.ProcessEvent(evt)

	def on_paint(self, event):
		dc = wx.AutoBufferedPaintDC(self)
		w, h = self.GetClientSize()
		bg = self.GetParent().GetBackgroundColour()
		if not bg.IsOk():
			bg = wx.SystemSettings.GetColour(wx.SYS_COLOUR_FRAMEBK)
		dc.SetBackground(wx.Brush(bg))
		dc.Clear()
		pad = 1
		track_h = max(12, h - 2 * pad)
		track_y = (h - track_h) // 2
		radius = track_h / 2
		if not self._enabled:
			track_color = wx.Colour(140, 140, 148)
		elif self._value:
			track_color = wx.Colour(52, 199, 89)
		else:
			track_color = wx.Colour(120, 122, 130)
		dc.SetBrush(wx.Brush(track_color))
		dc.SetPen(wx.Pen(track_color))
		dc.DrawRoundedRectangle(pad, track_y, w - 2 * pad, track_h, radius)
		knob_d = track_h - 2
		knob_x = (w - pad - knob_d - 1) if (self._value and self._enabled) else (pad + 1)
		dc.SetBrush(wx.Brush(wx.Colour(255, 255, 255)))
		dc.SetPen(wx.Pen(wx.Colour(220, 220, 220)))
		dc.DrawCircle(knob_x + knob_d // 2, track_y + 1 + knob_d // 2, knob_d // 2)


class QueueListDialog(wx.Dialog):
	"""Scrollable, searchable list of images in one annotator queue."""

	def __init__(self, parent, queue_title, paths, image_states: Optional[dict[str, ImageState]] = None):
		super().__init__(parent, title=f'{queue_title} images', size=(520, 520))
		self._all_paths = list(paths)
		self._image_states = image_states or {}
		self._visible_paths = []
		self.selected_path = None

		root = wx.BoxSizer(wx.VERTICAL)
		self.search = wx.SearchCtrl(self, style=wx.TE_PROCESS_ENTER)
		self.search.SetDescriptiveText('Search filenames…')
		self.search.ShowCancelButton(True)
		self.search.Bind(wx.EVT_TEXT, lambda e: self.refill(self.search.GetValue()))
		self.search.Bind(wx.EVT_SEARCHCTRL_CANCEL_BTN, lambda e: (self.search.ChangeValue(''), self.refill('')))
		self.search.Bind(wx.EVT_TEXT_ENTER, self.on_activate)
		root.Add(self.search, 0, wx.EXPAND | wx.ALL, 10)

		self.listbox = wx.ListBox(self, style=wx.LB_SINGLE)
		self.listbox.Bind(wx.EVT_LISTBOX_DCLICK, self.on_activate)
		self.listbox.Bind(wx.EVT_KEY_DOWN, self.on_list_key)
		root.Add(self.listbox, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 10)

		self.status = wx.StaticText(self, label='')
		root.Add(self.status, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

		buttons = wx.BoxSizer(wx.HORIZONTAL)
		copy_btn = wx.Button(self, label='Copy filenames')
		copy_btn.Bind(wx.EVT_BUTTON, self.on_copy_all)
		buttons.Add(copy_btn, 0, wx.RIGHT, 8)
		buttons.AddStretchSpacer(1)
		go_btn = wx.Button(self, label='Go to image')
		go_btn.Bind(wx.EVT_BUTTON, self.on_activate)
		cancel_btn = wx.Button(self, wx.ID_CANCEL, label='Close')
		buttons.Add(go_btn, 0, wx.RIGHT, 8)
		buttons.Add(cancel_btn, 0)
		root.Add(buttons, 0, wx.EXPAND | wx.ALL, 10)

		self.SetSizer(root)
		self.refill('')
		self.search.SetFocus()

	def refill(self, query):
		needle = query.strip().lower()
		self.listbox.Clear()
		self._visible_paths = []
		for path in self._all_paths:
			name = os.path.basename(path)
			if needle and needle not in name.lower():
				continue
			self._visible_paths.append(path)
			st = self._image_states.get(name)
			if st is not None and st.confidences:
				label = f'{name}   [min conf: {int(round(st.min_confidence() * 100))}%]'
			else:
				label = name
			self.listbox.Append(label)
		total = len(self._all_paths)
		shown = len(self._visible_paths)
		self.status.SetLabel(f'Showing {shown} of {total}' if needle else f'{shown} image{"s" if shown != 1 else ""}')

	def on_list_key(self, event):
		if event.GetKeyCode() in (wx.WXK_RETURN, wx.WXK_NUMPAD_ENTER):
			self.on_activate(event)
		else:
			event.Skip()

	def on_activate(self, event):
		index = self.listbox.GetSelection()
		if index == wx.NOT_FOUND or index < 0 or index >= len(self._visible_paths):
			return
		self.selected_path = self._visible_paths[index]
		self.EndModal(wx.ID_OK)

	def on_copy_all(self, event):
		text = '\n'.join(os.path.basename(p) for p in self._visible_paths)
		if wx.TheClipboard.Open():
			wx.TheClipboard.SetData(wx.TextDataObject(text))
			wx.TheClipboard.Close()


class AnnotatedFilterDialog(wx.Dialog):
	"""Per-class count filter for the Annotated queue."""

	def __init__(self, parent, class_names, max_counts, current_filters):
		super().__init__(parent, title='Filter Annotated by Object Count', size=(500, 380))
		self.class_names = list(class_names)
		self.max_counts = dict(max_counts)
		self.result_filters = None
		self._rows = {}

		root = wx.BoxSizer(wx.VERTICAL)
		hint = wx.StaticText(self, label='Require counts per class (AND). Leave "Any" to ignore a class.')
		hint.Wrap(460)
		root.Add(hint, 0, wx.ALL, 12)

		scroll = wx.ScrolledWindow(self, style=wx.VSCROLL)
		scroll.SetScrollRate(0, 10)
		grid = wx.FlexGridSizer(cols=2, hgap=12, vgap=8)
		grid.AddGrowableCol(1, 1)

		for classname in self.class_names:
			max_count = int(self.max_counts.get(classname, 0) or 0)
			grid.Add(wx.StaticText(scroll, label=classname), 0, wx.ALIGN_CENTER_VERTICAL)
			row_panel = wx.Panel(scroll)
			row_sizer = wx.BoxSizer(wx.HORIZONTAL)
			existing = current_filters.get(classname)
			if max_count >= 10:
				min_box = wx.TextCtrl(row_panel, size=(60, -1))
				max_box = wx.TextCtrl(row_panel, size=(60, -1))
				any_btn = wx.ToggleButton(row_panel, label='Any', size=(52, -1))
				if existing is None:
					any_btn.SetValue(True)
					min_box.Disable()
					max_box.Disable()
				elif isinstance(existing, tuple):
					if existing[0] is not None:
						min_box.SetValue(str(existing[0]))
					if existing[1] is not None:
						max_box.SetValue(str(existing[1]))
				else:
					min_box.SetValue(str(int(existing)))
					max_box.SetValue(str(int(existing)))

				def _toggle(e, a=any_btn, mn=min_box, mx=max_box):
					use_any = a.GetValue()
					mn.Enable(not use_any)
					mx.Enable(not use_any)
					if use_any:
						mn.ChangeValue('')
						mx.ChangeValue('')

				any_btn.Bind(wx.EVT_TOGGLEBUTTON, _toggle)
				row_sizer.Add(any_btn, 0, wx.RIGHT, 8)
				row_sizer.Add(wx.StaticText(row_panel, label='min'), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
				row_sizer.Add(min_box, 0, wx.RIGHT, 8)
				row_sizer.Add(wx.StaticText(row_panel, label='max'), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
				row_sizer.Add(max_box, 0)
				row_panel.SetSizer(row_sizer)
				self._rows[classname] = ('range', any_btn, min_box, max_box)
			else:
				choices = ['Any'] + [str(i) for i in range(0, max_count + 1)]
				choice = wx.Choice(row_panel, choices=choices)
				choice.SetSelection(0)
				if isinstance(existing, int) and 0 <= existing <= max_count:
					choice.SetSelection(existing + 1)
				row_sizer.Add(choice, 1, wx.EXPAND)
				row_panel.SetSizer(row_sizer)
				self._rows[classname] = ('exact', choice)
			grid.Add(row_panel, 1, wx.EXPAND)

		scroll.SetSizer(grid)
		root.Add(scroll, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)

		buttons = wx.BoxSizer(wx.HORIZONTAL)
		clear_btn = wx.Button(self, label='Clear all')
		clear_btn.Bind(wx.EVT_BUTTON, self.on_clear_all)
		buttons.Add(clear_btn, 0)
		buttons.AddStretchSpacer(1)
		ok_btn = wx.Button(self, wx.ID_OK, label='Apply')
		ok_btn.Bind(wx.EVT_BUTTON, self.on_apply)
		buttons.Add(ok_btn, 0, wx.RIGHT, 8)
		buttons.Add(wx.Button(self, wx.ID_CANCEL, label='Cancel'), 0)
		root.Add(buttons, 0, wx.EXPAND | wx.ALL, 12)
		self.SetSizer(root)
		self.CentreOnParent()

	def on_clear_all(self, event):
		for row in self._rows.values():
			if row[0] == 'exact':
				row[1].SetSelection(0)
			else:
				_, any_btn, mn, mx = row
				any_btn.SetValue(True)
				mn.ChangeValue('')
				mx.ChangeValue('')
				mn.Disable()
				mx.Disable()

	def on_apply(self, event):
		filters = {}
		try:
			for cname, row in self._rows.items():
				if row[0] == 'exact':
					sel = row[1].GetSelection()
					if sel > 0:
						filters[cname] = sel - 1
				else:
					_, any_btn, mn, mx = row
					if any_btn.GetValue():
						continue
					lo = int(mn.GetValue().strip()) if mn.GetValue().strip() else None
					hi = int(mx.GetValue().strip()) if mx.GetValue().strip() else None
					if lo is not None and hi is not None and lo > hi:
						raise ValueError(f'{cname}: min cannot exceed max.')
					if lo is not None or hi is not None:
						filters[cname] = (lo, hi)
		except ValueError as exc:
			wx.MessageBox(str(exc), 'Invalid Filter', wx.OK | wx.ICON_ERROR)
			return
		self.result_filters = filters
		self.EndModal(wx.ID_OK)


class PanelLv1_AnnotationModule(wx.Panel):

	def __init__(self, parent):
		super().__init__(parent)
		self.notebook = parent
		self.dispaly_window()

	def dispaly_window(self):
		boxsizer = wx.BoxSizer(wx.VERTICAL)
		boxsizer.Add(0, 50, 0)

		btns = [
			(
				'Open / Create Annotation Project',
				self.open_project_setup,
				'Unified AI-assisted annotation workspace with auto-save, queues, SAM2 click/box, and active-learning flywheel.',
			),
			(
				'Annotate Automatically (Batch)',
				self.auto_annotate,
				'Use a trained Annotator to batch-annotate a folder of images.',
			),
			(
				'Merge Datasets',
				self.merge_datasets,
				'Combine two folders of images and COCO annotations with side-by-side collision review.',
			),
			(
				'Image Sampler (Pool → Dataset)',
				self.image_sampler,
				'Randomly sample new unlabeled images from a frame pool into a dataset folder without overwriting.',
			),
		]
		for label, handler, tip in btns:
			b = wx.Button(self, label=label, size=(320, 42))
			b.Bind(wx.EVT_BUTTON, handler)
			wx.Button.SetToolTip(b, tip)
			boxsizer.Add(b, 0, wx.ALIGN_CENTER | wx.BOTTOM, 10)

		self.SetSizer(boxsizer)

	def open_project_setup(self, event):
		from .gui_main import open_or_select_page
		open_or_select_page(self.notebook, 'Annotation Project', lambda: PanelLv2_ProjectSetup(self.notebook))

	def auto_annotate(self, event):
		from .gui_main import open_or_select_page
		open_or_select_page(self.notebook, 'Annotate Automatically', lambda: PanelLv2_AutoAnnotation(self.notebook))

	def merge_datasets(self, event):
		from .gui_main import open_or_select_page
		open_or_select_page(self.notebook, 'Merge Datasets', lambda: PanelLv2_MergeDatasets(self.notebook))

	def image_sampler(self, event):
		from .gui_main import open_or_select_page
		open_or_select_page(self.notebook, 'Image Sampler', lambda: PanelLv2_ImageSampler(self.notebook))


def _confirm_and_reset_project(parent, folder: str) -> bool:
	"""Confirm and reset EZannot metadata in folder while keeping images and exported annotations.json."""
	if not folder or not os.path.isdir(folder):
		wx.MessageBox(f'Folder not found:\n{folder}', 'Missing Folder', wx.OK | wx.ICON_ERROR)
		return False
	dlg = wx.Dialog(parent, title='Reset Project', size=(460, 220))
	s = wx.BoxSizer(wx.VERTICAL)
	msg = wx.StaticText(
		dlg,
		label=(
			f'Reset EZannot saved state for:\n{folder}\n\n'
			'This deletes .ezannot_project.json, .ezannot_draft_annotations.json, '
			'and .ezannot_cache/.\nYour images and exported annotations.json are kept.'
		),
	)
	msg.Wrap(420)
	s.Add(msg, 0, wx.ALL, 14)
	chk_models = wx.CheckBox(dlg, label='Also delete trained models/ folder')
	s.Add(chk_models, 0, wx.LEFT | wx.RIGHT | wx.BOTTOM, 14)
	btns = wx.BoxSizer(wx.HORIZONTAL)
	btns.AddStretchSpacer(1)
	btn_ok = wx.Button(dlg, wx.ID_OK, label='Reset Project')
	btns.Add(btn_ok, 0, wx.RIGHT, 8)
	btns.Add(wx.Button(dlg, wx.ID_CANCEL, label='Cancel'), 0)
	s.Add(btns, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 14)
	dlg.SetSizer(s)
	dlg.CentreOnParent()
	res = dlg.ShowModal()
	del_models = chk_models.GetValue()
	dlg.Destroy()
	if res != wx.ID_OK:
		return False
	reset_project_folder(folder, delete_models=del_models)
	return True


class ProjectInfoDialog(wx.Dialog):
	"""Show where EZannot stores project files with shortcuts to open the folder or reset state."""

	def __init__(self, parent, project_state: ProjectState):
		super().__init__(parent, title='Project Storage & Reset', size=(560, 320))
		self.project_state = project_state
		self.did_reset = False
		folder = project_state.image_dir
		recent_path = RecentProjectsStore().config_path

		root = wx.BoxSizer(wx.VERTICAL)
		intro = wx.StaticText(self, label='Project files stored for this dataset:')
		f = intro.GetFont()
		f.SetWeight(wx.FONTWEIGHT_BOLD)
		intro.SetFont(f)
		root.Add(intro, 0, wx.ALL, 12)

		info_lines = [
			f'Project folder:\n  {folder}',
			f'State file:\n  {os.path.join(folder, PROJECT_FILENAME)}',
			f'Draft annotations:\n  {os.path.join(folder, DRAFT_ANNOTATIONS_FILENAME)}',
			f'Trained models:\n  {os.path.join(folder, "models")}',
			f'Diversity cache:\n  {os.path.join(folder, ".ezannot_cache")}',
			f'Recent projects list:\n  {recent_path}',
		]
		txt = wx.TextCtrl(
			self,
			value='\n\n'.join(info_lines),
			style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_WORDWRAP,
		)
		root.Add(txt, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)

		btns = wx.BoxSizer(wx.HORIZONTAL)
		btn_open = wx.Button(self, label='Open in Finder' if sys.platform == 'darwin' else 'Open Folder')
		btn_open.Bind(wx.EVT_BUTTON, self._on_open_folder)
		btn_reset = wx.Button(self, label='Reset Project...')
		btn_reset.Bind(wx.EVT_BUTTON, self._on_reset)
		btns.Add(btn_open, 0, wx.RIGHT, 8)
		btns.Add(btn_reset, 0)
		btns.AddStretchSpacer(1)
		btns.Add(wx.Button(self, wx.ID_CLOSE, label='Close'), 0)
		root.Add(btns, 0, wx.EXPAND | wx.ALL, 12)

		self.SetSizer(root)
		self.CentreOnParent()

	def _on_open_folder(self, event):
		folder = self.project_state.image_dir
		if not folder or not os.path.isdir(folder):
			return
		try:
			if sys.platform == 'darwin':
				subprocess.Popen(['open', folder])
			elif sys.platform == 'win32':
				os.startfile(folder)
			else:
				subprocess.Popen(['xdg-open', folder])
		except Exception as exc:
			wx.MessageBox(f'Could not open folder:\n{exc}', 'Error', wx.OK | wx.ICON_ERROR)

	def _on_reset(self, event):
		if _confirm_and_reset_project(self, self.project_state.image_dir):
			self.did_reset = True
			self.EndModal(wx.ID_OK)


class PanelLv2_ProjectSetup(wx.Panel):
	"""Streamlined single-screen project setup with auto-detection of existing state & SAM2 models."""

	def __init__(self, parent, initial_image_dir: str = ''):
		super().__init__(parent)
		self.notebook = parent
		self.recent_store = RecentProjectsStore()
		self.sam2_models = discover_sam2_models(extra_dirs=[self.recent_store.default_sam2_model_dir])
		self.image_dir = initial_image_dir
		self.export_dir = ''
		self.pool_dir = ''
		self.active_annotator_dir = ''
		self.selected_sam2_dir = ''
		self._build_ui()
		if self.image_dir and os.path.isdir(self.image_dir):
			self._load_folder_metadata(self.image_dir)

	def _build_ui(self):
		root = wx.BoxSizer(wx.VERTICAL)
		title = wx.StaticText(self, label='Create or Open an Annotation Project')
		tf = title.GetFont()
		tf.SetPointSize(tf.GetPointSize() + 3)
		tf.SetWeight(wx.FONTWEIGHT_BOLD)
		title.SetFont(tf)
		root.Add(title, 0, wx.ALL, 16)

		grid = wx.FlexGridSizer(cols=3, hgap=12, vgap=10)
		grid.AddGrowableCol(1, 1)

		# Image folder
		btn_img = wx.Button(self, label='Image Folder…', size=(190, 34))
		btn_img.Bind(wx.EVT_BUTTON, self._on_pick_image_dir)
		self.txt_img_dir = wx.TextCtrl(self)
		self.txt_img_dir.Bind(wx.EVT_TEXT, self._on_img_dir_text)
		self.lbl_img_info = wx.StaticText(self, label='Required')
		grid.Add(btn_img, 0, wx.ALIGN_CENTER_VERTICAL)
		grid.Add(self.txt_img_dir, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
		grid.Add(self.lbl_img_info, 0, wx.ALIGN_CENTER_VERTICAL)

		# Project name
		grid.Add(wx.StaticText(self, label='Project Name:'), 0, wx.ALIGN_CENTER_VERTICAL | wx.ALIGN_RIGHT)
		self.txt_proj_name = wx.TextCtrl(self)
		grid.Add(self.txt_proj_name, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
		grid.Add(wx.StaticText(self, label=''), 0, wx.ALIGN_CENTER_VERTICAL)

		# Classes
		grid.Add(wx.StaticText(self, label='Classes (comma-separated):'), 0, wx.ALIGN_CENTER_VERTICAL | wx.ALIGN_RIGHT)
		self.txt_classes = wx.TextCtrl(self)
		self.txt_classes.SetHint('e.g., subject1, subject2')
		grid.Add(self.txt_classes, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
		grid.Add(wx.StaticText(self, label=''), 0, wx.ALIGN_CENTER_VERTICAL)

		# SAM2 Model selector
		btn_sam = wx.Button(self, label='Browse SAM2…', size=(190, 34))
		btn_sam.Bind(wx.EVT_BUTTON, self._on_browse_sam2)
		choices = ['(SAM2 Off)'] + [m[0] for m in self.sam2_models]
		self.choice_sam2 = wx.Choice(self, choices=choices)
		if self.sam2_models:
			default_idx = 1
			for i, m in enumerate(self.sam2_models, start=1):
				if self.recent_store.default_sam2_model_dir and os.path.realpath(m[1]) == os.path.realpath(self.recent_store.default_sam2_model_dir):
					default_idx = i
					break
			self.choice_sam2.SetSelection(default_idx)
			self.selected_sam2_dir = self.sam2_models[default_idx - 1][1]
		else:
			self.choice_sam2.SetSelection(0)
		self.choice_sam2.Bind(wx.EVT_CHOICE, self._on_sam2_choice)
		grid.Add(btn_sam, 0, wx.ALIGN_CENTER_VERTICAL)
		grid.Add(self.choice_sam2, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
		grid.Add(wx.StaticText(self, label=''), 0, wx.ALIGN_CENTER_VERTICAL)

		# Export folder
		btn_exp = wx.Button(self, label='Export Folder (optional)…', size=(190, 34))
		btn_exp.Bind(wx.EVT_BUTTON, self._on_pick_export_dir)
		self.txt_export_dir = wx.TextCtrl(self)
		grid.Add(btn_exp, 0, wx.ALIGN_CENTER_VERTICAL)
		grid.Add(self.txt_export_dir, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
		grid.Add(wx.StaticText(self, label='COCO export'), 0, wx.ALIGN_CENTER_VERTICAL)

		# Pool folder
		btn_pool = wx.Button(self, label='Frame Pool (optional)…', size=(190, 34))
		btn_pool.Bind(wx.EVT_BUTTON, self._on_pick_pool_dir)
		self.txt_pool_dir = wx.TextCtrl(self)
		grid.Add(btn_pool, 0, wx.ALIGN_CENTER_VERTICAL)
		grid.Add(self.txt_pool_dir, 1, wx.EXPAND | wx.ALIGN_CENTER_VERTICAL)
		grid.Add(wx.StaticText(self, label='Source pool'), 0, wx.ALIGN_CENTER_VERTICAL)

		root.Add(grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 16)

		self.lbl_detect_banner = wx.StaticText(self, label='')
		root.Add(self.lbl_detect_banner, 0, wx.LEFT | wx.RIGHT | wx.TOP, 16)

		btn_row = wx.BoxSizer(wx.HORIZONTAL)
		self.btn_reset = wx.Button(self, label='Reset Project...', size=(140, 36))
		self.btn_reset.Bind(wx.EVT_BUTTON, self._on_reset_project)
		self.btn_reset.Hide()
		btn_row.Add(self.btn_reset, 0, wx.ALIGN_CENTER_VERTICAL)
		btn_row.AddStretchSpacer(1)
		self.btn_launch = wx.Button(self, label='Open Workspace  →', size=(220, 42))
		self.btn_launch.Bind(wx.EVT_BUTTON, self._on_launch)
		btn_row.Add(self.btn_launch, 0)
		root.Add(btn_row, 0, wx.EXPAND | wx.ALL, 20)

		self.SetSizer(root)

	def _on_pick_image_dir(self, event):
		dlg = wx.DirDialog(self, 'Select image / project folder', '', style=wx.DD_DEFAULT_STYLE)
		if dlg.ShowModal() == wx.ID_OK:
			path = dlg.GetPath()
			self.txt_img_dir.SetValue(path)
			self._load_folder_metadata(path)
		dlg.Destroy()

	def _on_img_dir_text(self, event):
		path = self.txt_img_dir.GetValue().strip()
		if not path:
			self.lbl_img_info.SetLabel('Required')
			self.lbl_img_info.SetForegroundColour(wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))
			self.btn_reset.Hide()
			self.Layout()
			return
		if os.path.isdir(path):
			self.image_dir = path
			self.lbl_img_info.SetForegroundColour(wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))
			self.btn_reset.Show(project_exists(path))
		else:
			self.lbl_img_info.SetLabel('Folder not found')
			self.lbl_img_info.SetForegroundColour(wx.Colour(231, 76, 60))
			self.btn_reset.Hide()
		self.Layout()

	def _on_reset_project(self, event):
		folder = self.txt_img_dir.GetValue().strip()
		if _confirm_and_reset_project(self, folder):
			self.txt_classes.SetValue('')
			self._load_folder_metadata(folder)
			wx.MessageBox('Project state reset. Images and annotations.json were kept.', 'Reset Complete', wx.OK | wx.ICON_INFORMATION)

	def _load_folder_metadata(self, folder: str):
		self.image_dir = folder
		if self.txt_img_dir.GetValue().strip() != folder:
			self.txt_img_dir.ChangeValue(folder)
		state, info, recovered = ProjectState.load(folder)
		paths = reconcile_images(state, info, folder)
		self.lbl_img_info.SetLabel(f'{len(paths)} images')
		self.lbl_img_info.SetForegroundColour(wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))
		if not self.txt_proj_name.GetValue().strip() or project_exists(folder):
			self.txt_proj_name.SetValue(state.project_name)
		if state.class_names:
			self.txt_classes.SetValue(', '.join(state.class_names))
		if state.export_dir:
			self.txt_export_dir.SetValue(state.export_dir)
		else:
			self.txt_export_dir.SetValue(folder + '_export')
		if state.pool_dir:
			self.txt_pool_dir.SetValue(state.pool_dir)
		if state.sam2_model_dir and os.path.isdir(state.sam2_model_dir):
			pt, cfg = _find_pt_yaml(state.sam2_model_dir)
			if pt and cfg and is_valid_sam2_checkpoint(pt):
				self._ensure_sam2_in_choice(state.sam2_model_dir)
		self.active_annotator_dir = state.active_annotator_dir

		if project_exists(folder):
			counts = state.status_counts([os.path.basename(p) for p in paths])
			msg = (
				f'Saved project found: {counts[STATUS_ANNOTATED]} annotated, '
				f'{counts[STATUS_AI_SUGGESTED]} AI-suggested, {counts[STATUS_PENDING]} pending, '
				f'{counts[STATUS_NO_SUBJECT]} no subject.'
			)
			if recovered:
				msg += ' (Recovered from backup.)'
			self.lbl_detect_banner.SetLabel(msg)
			self.lbl_detect_banner.SetForegroundColour(wx.Colour(46, 204, 113))
			self.btn_reset.Show(True)
		elif info:
			self.lbl_detect_banner.SetLabel(f'Detected existing COCO annotations ({len(info)} image records). Ready to import.')
			self.lbl_detect_banner.SetForegroundColour(wx.Colour(52, 152, 219))
			self.btn_reset.Show(False)
		else:
			self.lbl_detect_banner.SetLabel('New project. Progress saves to .ezannot_project.json in this folder.')
			self.lbl_detect_banner.SetForegroundColour(wx.SystemSettings.GetColour(wx.SYS_COLOUR_WINDOWTEXT))
			self.btn_reset.Show(False)
		self.Layout()

	def _ensure_sam2_in_choice(self, folder: str):
		for i, m in enumerate(self.sam2_models, start=1):
			if os.path.realpath(m[1]) == os.path.realpath(folder):
				self.choice_sam2.SetSelection(i)
				self.selected_sam2_dir = m[1]
				return
		pt, cfg = _find_pt_yaml(folder)
		if pt and cfg:
			label = f'{os.path.basename(os.path.normpath(folder))} ({os.path.basename(pt)})'
			self.sam2_models.append((label, folder, pt, cfg))
			self.choice_sam2.Append(label)
			self.choice_sam2.SetSelection(len(self.sam2_models))
			self.selected_sam2_dir = folder

	def _on_sam2_choice(self, event):
		sel = self.choice_sam2.GetSelection()
		if sel <= 0:
			self.selected_sam2_dir = ''
		else:
			self.selected_sam2_dir = self.sam2_models[sel - 1][1]

	def _on_browse_sam2(self, event):
		dlg = wx.DirDialog(self, 'Select SAM2 model folder (.pt + .yaml)', '', style=wx.DD_DEFAULT_STYLE)
		if dlg.ShowModal() == wx.ID_OK:
			folder = dlg.GetPath()
			pt, cfg = _find_pt_yaml(folder)
			if not pt or not cfg:
				wx.MessageBox('Selected folder must contain both a .pt checkpoint and a .yaml config file.', 'Invalid SAM2 Folder', wx.OK | wx.ICON_ERROR)
			elif not is_valid_sam2_checkpoint(pt):
				wx.MessageBox(
					f'"{os.path.basename(pt)}" is a Git LFS pointer stub (not downloaded weights).\n\n'
					'Select a folder containing the real downloaded SAM2 .pt file.',
					'Invalid SAM2 Checkpoint',
					wx.OK | wx.ICON_ERROR,
				)
			else:
				self._ensure_sam2_in_choice(folder)
		dlg.Destroy()

	def _on_pick_export_dir(self, event):
		dlg = wx.DirDialog(self, 'Select export folder', '', style=wx.DD_DEFAULT_STYLE)
		if dlg.ShowModal() == wx.ID_OK:
			self.txt_export_dir.SetValue(dlg.GetPath())
		dlg.Destroy()

	def _on_pick_pool_dir(self, event):
		dlg = wx.DirDialog(self, 'Select raw image pool folder', '', style=wx.DD_DEFAULT_STYLE)
		if dlg.ShowModal() == wx.ID_OK:
			self.txt_pool_dir.SetValue(dlg.GetPath())
		dlg.Destroy()

	def _on_launch(self, event):
		image_dir = self.txt_img_dir.GetValue().strip()
		if not image_dir or not os.path.isdir(image_dir):
			wx.MessageBox('Please select a valid image folder.', 'Missing Image Folder', wx.OK | wx.ICON_ERROR)
			return
		raw_classes = [c.strip() for c in self.txt_classes.GetValue().split(',') if c.strip()]
		if not raw_classes:
			wx.MessageBox('Please enter at least one class name (e.g., monkey).', 'Missing Classes', wx.OK | wx.ICON_ERROR)
			return

		state, info, _ = ProjectState.load(image_dir)
		state.project_name = self.txt_proj_name.GetValue().strip() or os.path.basename(os.path.normpath(image_dir))
		state.image_dir = image_dir
		state.export_dir = self.txt_export_dir.GetValue().strip() or (image_dir + '_export')
		state.pool_dir = self.txt_pool_dir.GetValue().strip()
		state.sam2_model_dir = self.selected_sam2_dir
		if self.active_annotator_dir:
			state.active_annotator_dir = self.active_annotator_dir
		state.set_classes_from_names(raw_classes)
		paths = reconcile_images(state, info, image_dir)
		if not paths:
			wx.MessageBox('No supported images found in that folder.', 'Empty Folder', wx.OK | wx.ICON_WARNING)
			return

		state.save(image_dir, info)
		RecentProjectsStore().record_project(state, total_images=len(paths))
		WindowLv3_UnifiedEditor(None, state, info, paths)


def open_project_workspace(parent, folder: str, on_saved: Optional[Callable] = None):
	"""Open an existing project folder directly into the unified editor."""
	if not folder or not os.path.isdir(folder):
		wx.MessageBox(f'Folder not found:\n{folder}', 'Error', wx.OK | wx.ICON_ERROR)
		return None
	state, info, recovered = ProjectState.load(folder)
	paths = reconcile_images(state, info, folder)
	if not paths:
		wx.MessageBox('No supported images found in this folder.', 'Empty Folder', wx.OK | wx.ICON_WARNING)
		return None
	pt_cur, cfg_cur = _find_pt_yaml(state.sam2_model_dir) if state.sam2_model_dir else (None, None)
	if not (pt_cur and cfg_cur and is_valid_sam2_checkpoint(pt_cur)):
		recent = RecentProjectsStore()
		healed = ''
		if recent.default_sam2_model_dir and os.path.isdir(recent.default_sam2_model_dir):
			pt_d, cfg_d = _find_pt_yaml(recent.default_sam2_model_dir)
			if pt_d and cfg_d and is_valid_sam2_checkpoint(pt_d):
				healed = recent.default_sam2_model_dir
		if not healed:
			models = discover_sam2_models()
			if models:
				healed = models[0][1]
		state.sam2_model_dir = healed
	if not state.classes:
		dlg = wx.TextEntryDialog(parent, 'Enter class names (comma-separated):', 'Object Classes', value='subject')
		if dlg.ShowModal() != wx.ID_OK or not dlg.GetValue().strip():
			dlg.Destroy()
			return None
		state.set_classes_from_names([c.strip() for c in dlg.GetValue().split(',') if c.strip()])
		dlg.Destroy()
	if recovered:
		wx.MessageBox(
			'Primary save file was damaged; your project was recovered from the latest backup (.bak).',
			'Recovered from Backup',
			wx.OK | wx.ICON_INFORMATION,
		)
	state.save(folder, info)
	RecentProjectsStore().record_project(state, total_images=len(paths))
	return WindowLv3_UnifiedEditor(None, state, info, paths, on_saved=on_saved)


class WindowLv3_UnifiedEditor(wx.Frame):
	"""Unified, auto-saved, high-speed AI annotation editor combining queues + live review + SAM2."""

	def __init__(
		self,
		parent,
		project_state: ProjectState,
		information: dict,
		image_paths: list[str],
		on_saved: Optional[Callable] = None,
	):
		try:
			mon = get_monitors()[0]
			win_w = min(max(1220, int(mon.width * 0.90)), mon.width - 20)
			win_h = min(max(760, int(mon.height * 0.88)), mon.height - 60)
		except Exception:
			win_w, win_h = 1320, 820

		super().__init__(
			parent,
			title=f'EZannot - {project_state.project_name}',
			size=(win_w, win_h),
			pos=(20, 40),
		)

		self.project_state = project_state
		self.information = information
		self.image_paths = list(image_paths)
		self.on_saved = on_saved

		self.sam2_service = SAM2Service(max_cache=5)
		self.history = UndoRedoStack(maxlen=50)
		self.clipboard_payload: Optional[dict] = None

		self.active_queue: str = project_state.last_queue if project_state.last_queue in QUEUE_ORDER else STATUS_PENDING
		self._queue_sort_prefs: dict[str, str] = {
			STATUS_PENDING: SORT_DIVERSE,
			STATUS_AI_SUGGESTED: SORT_LOW_CONF,
			STATUS_ANNOTATED: SORT_RECENT,
			STATUS_REVIEW: SORT_FILENAME,
			STATUS_NO_SUBJECT: SORT_FILENAME,
		}
		self.sort_mode: str = self._queue_sort_prefs.get(self.active_queue, SORT_FILENAME)
		self._diverse_rank: dict[str, int] = {}
		self._nav_back_stack: list[str] = []
		self._closing_after_reset: bool = False
		self.annotated_filters: dict = {}
		self.current_image_id: int = 0
		self.active_class_name: str = project_state.class_names[0] if project_state.class_names else 'subject'
		if not project_state.classes:
			project_state.add_class(self.active_class_name)

		self.epsilon_ratio: float = 0.005
		self.confidence_threshold: float = 0.0

		# Draft annotation state
		self.draft_polygon: list[tuple[int, int]] = []
		self.fg_points: list[tuple[int, int]] = []
		self.bg_points: list[tuple[int, int]] = []
		self.draft_box: Optional[tuple[int, int, int, int]] = None
		self.draft_mask_score: Optional[float] = None
		self._vertex_drag_before: Optional[dict] = None
		self._vertex_drag_state_before: Optional[dict] = None

		self._queue_last_path: dict[str, Optional[str]] = {}
		self._dirty: bool = False
		self._save_timer = wx.Timer(self)
		self.Bind(wx.EVT_TIMER, self._on_autosave_timer, self._save_timer)
		self.Bind(wx.EVT_CLOSE, self._on_close)

		self._init_ui()
		self._select_initial_image()
		self.Bind(wx.EVT_CHAR_HOOK, self.on_key_press)
		self.Bind(wx.EVT_KEY_UP, self.on_key_up)
		self.Show()
		self.Centre()
		wx.CallAfter(self.Layout)
		wx.CallAfter(self.canvas.fit_to_view)

	def _init_ui(self) -> None:
		root_panel = wx.Panel(self)
		root = wx.BoxSizer(wx.VERTICAL)

		# --- Row 1: Primary action & flywheel toolbar ---
		toolbar = wx.BoxSizer(wx.HORIZONTAL)
		btn_help = wx.Button(root_panel, label='?', size=(30, 30))
		btn_help.Bind(wx.EVT_BUTTON, lambda e: (show_manual_annotation_help(self), self.canvas.SetFocus()))
		toolbar.Add(btn_help, 0, wx.RIGHT | wx.ALIGN_CENTER_VERTICAL, 6)

		self.btn_prev = wx.Button(root_panel, label='← Prev', size=(74, 30))
		self.btn_prev.Bind(wx.EVT_BUTTON, lambda e: self.navigate_prev())
		self.btn_next = wx.Button(root_panel, label='Next →', size=(74, 30))
		self.btn_next.Bind(wx.EVT_BUTTON, lambda e: self.navigate_next())
		toolbar.Add(self.btn_prev, 0, wx.RIGHT, 4)
		toolbar.Add(self.btn_next, 0, wx.RIGHT, 8)

		self.btn_accept = wx.Button(root_panel, label='Accept AI (A)', size=(102, 30))
		self.btn_accept.Bind(wx.EVT_BUTTON, lambda e: self.accept_current_ai())
		self.btn_no_subj = wx.Button(root_panel, label='No Subject (N)', size=(108, 30))
		self.btn_no_subj.Bind(wx.EVT_BUTTON, lambda e: self.mark_no_subject_and_next())
		self.btn_review = wx.Button(root_panel, label='Review (R)', size=(86, 30))
		self.btn_review.Bind(wx.EVT_BUTTON, lambda e: self.toggle_review_flag())
		toolbar.Add(self.btn_accept, 0, wx.RIGHT, 4)
		toolbar.Add(self.btn_no_subj, 0, wx.RIGHT, 4)
		toolbar.Add(self.btn_review, 0, wx.RIGHT, 8)

		self.btn_undo = wx.Button(root_panel, label='Undo', size=(58, 30))
		self.btn_undo.Bind(wx.EVT_BUTTON, lambda e: self.undo())
		self.btn_redo = wx.Button(root_panel, label='Redo', size=(58, 30))
		self.btn_redo.Bind(wx.EVT_BUTTON, lambda e: self.redo())
		toolbar.Add(self.btn_undo, 0, wx.RIGHT, 4)
		toolbar.Add(self.btn_redo, 0, wx.RIGHT, 8)

		toolbar.AddStretchSpacer(1)

		# Flywheel toolbar slots
		self.flywheel_toolbar_sizer = wx.BoxSizer(wx.HORIZONTAL)
		toolbar.Add(self.flywheel_toolbar_sizer, 0, wx.ALIGN_CENTER_VERTICAL)
		self._build_flywheel_buttons(root_panel, self.flywheel_toolbar_sizer)

		self.btn_project = wx.Button(root_panel, label='Project', size=(72, 30))
		self.btn_project.Bind(wx.EVT_BUTTON, self.on_project_info_click)
		wx.Button.SetToolTip(self.btn_project, 'Show project storage paths or reset saved state.')
		toolbar.Add(self.btn_project, 0, wx.LEFT, 4)

		self.btn_export = wx.Button(root_panel, label='Export LabGym', size=(116, 30))
		self.btn_export.Bind(wx.EVT_BUTTON, self.on_export_click)
		toolbar.Add(self.btn_export, 0, wx.LEFT, 4)

		root.Add(toolbar, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

		# --- Row 2: Queue pills + search + filter + sort ---
		qrow = wx.BoxSizer(wx.HORIZONTAL)
		self.queue_buttons: dict[str, wx.ToggleButton] = {}
		self.annotated_filter_btn: Optional[wx.StaticText] = None
		for qid in QUEUE_ORDER:
			pair = wx.BoxSizer(wx.HORIZONTAL)
			btn = wx.ToggleButton(root_panel, label=f'{STATUS_LABELS[qid]} (0)', size=(128, 26))
			btn.Bind(wx.EVT_TOGGLEBUTTON, lambda e, q=qid: self.select_queue(q))
			pair.Add(btn, 0, wx.ALIGN_CENTER_VERTICAL)
			self.queue_buttons[qid] = btn

			list_icon = wx.StaticText(root_panel, label='☰')
			list_icon.SetCursor(wx.Cursor(wx.CURSOR_HAND))
			list_icon.Bind(wx.EVT_LEFT_DOWN, lambda e, q=qid: self.open_queue_list(q))
			wx.Window.SetToolTip(list_icon, f'Search & jump in {STATUS_LABELS[qid]}')
			pair.Add(list_icon, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 4)

			if qid == STATUS_ANNOTATED:
				ficon = wx.StaticText(root_panel, label='⚙')
				ficon.SetCursor(wx.Cursor(wx.CURSOR_HAND))
				ficon.Bind(wx.EVT_LEFT_DOWN, self.open_annotated_filter)
				wx.Window.SetToolTip(ficon, 'Filter Annotated by class counts')
				pair.Add(ficon, 0, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 4)
				self.annotated_filter_btn = ficon

			qrow.Add(pair, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 10)

		qrow.AddStretchSpacer(1)
		self.sort_choice = wx.Choice(root_panel, choices=[label for _, label in SORT_CHOICES])
		self.sort_choice.SetSelection(0)
		self.sort_choice.Bind(wx.EVT_CHOICE, self._on_sort_changed)
		qrow.Add(self.sort_choice, 0, wx.ALIGN_CENTER_VERTICAL)
		root.Add(qrow, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 6)

		# --- Row 3: Filename + LabGym info + progress gauge ---
		info_row = wx.BoxSizer(wx.HORIZONTAL)
		btn_fn_info = wx.Button(root_panel, label='i', size=(22, 22))
		btn_fn_info.Bind(wx.EVT_BUTTON, self._show_filename_info)
		self.lbl_filename = wx.StaticText(root_panel, label='', style=wx.ST_ELLIPSIZE_MIDDLE)
		self.lbl_progress = wx.StaticText(root_panel, label='')
		self.progress_gauge = wx.Gauge(root_panel, range=100, size=(160, 14), style=wx.GA_HORIZONTAL)
		info_row.Add(btn_fn_info, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
		info_row.Add(self.lbl_filename, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
		info_row.Add(self.lbl_progress, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		info_row.Add(self.progress_gauge, 0, wx.ALIGN_CENTER_VERTICAL)
		root.Add(info_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP | wx.BOTTOM, 6)

		# --- Main split: Canvas (left) + Sidebar (right) ---
		main_split = wx.BoxSizer(wx.HORIZONTAL)
		self.canvas = AnnotationCanvas(
			root_panel,
			callbacks={
				'sam_click': self._on_sam_click,
				'sam_box': self._on_sam_box,
				'polygon_click': self._on_polygon_click,
				'polygon_pop': self._on_polygon_pop,
				'commit_draft': self.commit_draft,
				'delete_polygon': self.delete_polygon,
				'delete_vertex': self.delete_vertex,
				'insert_vertex': self.insert_vertex,
				'begin_vertex_drag': self._on_begin_vertex_drag,
				'end_vertex_drag': self._on_end_vertex_drag,
				'selection_changed': self._on_canvas_selection_changed,
			},
		)
		self.sidebar = EditorSidebar(
			root_panel,
			callbacks={
				'tool_changed': self.set_tool,
				'toggle_sam2': self.toggle_sam2,
				'class_selected': self.set_active_class,
				'add_class': self.add_class_inline,
				'edit_class': self.edit_class_dialog,
				'pick_class_color': self.pick_class_color,
				'instance_selected': self._on_sidebar_instance_selected,
				'reclass_selected': self.reclassify_selected_instance,
				'delete_selected': self.delete_selected_instance,
				'confidence_changed': self._on_confidence_changed,
				'save_now': self.save_now,
			},
		)
		main_split.Add(self.canvas, 1, wx.EXPAND)
		main_split.Add(self.sidebar, 0, wx.EXPAND)
		root.Add(main_split, 1, wx.EXPAND)

		root_panel.SetSizer(root)
		self._update_sam2_sidebar()
		self._refresh_sidebar_classes()

	def _build_flywheel_buttons(self, parent, sizer):
		self.btn_sample = wx.Button(parent, label='+ Sample', size=(82, 30))
		self.btn_sample.Bind(wx.EVT_BUTTON, self.on_sample_click)
		wx.Button.SetToolTip(self.btn_sample, 'Sample more unlabeled frames from your pool folder into Pending.')

		self.btn_train = wx.Button(parent, label='Train', size=(64, 30))
		self.btn_train.Bind(wx.EVT_BUTTON, self.on_train_click)
		wx.Button.SetToolTip(self.btn_train, 'Quick-train a new Annotator round on verified frames (non-blocking).')

		self.btn_auto_label = wx.Button(parent, label='Auto-Label', size=(92, 30))
		self.btn_auto_label.Bind(wx.EVT_BUTTON, self.on_auto_annotate_click)
		wx.Button.SetToolTip(self.btn_auto_label, 'Run trained Annotator on Pending frames into AI-Suggested.')

		sizer.Add(self.btn_sample, 0, wx.RIGHT, 4)
		sizer.Add(self.btn_train, 0, wx.RIGHT, 4)
		sizer.Add(self.btn_auto_label, 0, wx.RIGHT, 4)

	def on_sample_click(self, event):
		from .gui_flywheel import SampleFromPoolDialog
		dlg = SampleFromPoolDialog(self, self.project_state)
		if dlg.ShowModal() == wx.ID_OK and dlg.copied_count > 0:
			self.image_paths = reconcile_images(self.project_state, self.information, self.project_state.image_dir)
			self.mark_dirty()
			self.save_now()
			self.select_queue(STATUS_PENDING)
		dlg.Destroy()
		self.canvas.SetFocus()

	def on_train_click(self, event):
		from .gui_flywheel import QuickTrainDialog
		self.save_now()
		dlg = QuickTrainDialog(self, self.project_state, self.information, self.image_paths)
		if dlg.ShowModal() == wx.ID_OK:
			self.save_now()
			launch_auto = dlg.launch_auto_annotate
			dlg.Destroy()
			if launch_auto:
				self.on_auto_annotate_click(None)
		else:
			dlg.Destroy()
		self.canvas.SetFocus()

	def on_auto_annotate_click(self, event):
		from .gui_flywheel import AutoAnnotateDialog
		pending = self._queue_paths(STATUS_PENDING)
		if not pending:
			wx.MessageBox('No Pending images left to Auto-Label.', 'Info', wx.OK | wx.ICON_INFORMATION)
			self.canvas.SetFocus()
			return
		dlg = AutoAnnotateDialog(self, self.project_state, pending)
		if dlg.ShowModal() == wx.ID_OK and dlg.results:
			sort_mode = dlg.selected_sort_mode
			results = dlg.results
			dlg.Destroy()
			self.apply_auto_annotate_results(results, sort_mode=sort_mode)
		else:
			dlg.Destroy()
		self.canvas.SetFocus()

	def apply_auto_annotate_results(self, results: dict, sort_mode: str = SORT_LOW_CONF) -> None:
		if not results:
			return
		images_before, images_after = {}, {}
		states_before, states_after = {}, {}
		now_ts = utc_now_iso()
		for img_name, pred in results.items():
			images_before[img_name] = snapshot_image_payload(self.information, img_name)
			states_before[img_name] = self.project_state.ensure_image_state(img_name).to_dict()

			polys = pred.get('polygons', [])
			cls_names = pred.get('class_names', [])
			confs = [float(c) for c in pred.get('confidences', [])]
			self.information[img_name] = {
				'polygons': polys,
				'class_names': cls_names,
				'confidences': confs,
			}
			st = self.project_state.ensure_image_state(img_name)
			st.status = STATUS_AI_SUGGESTED
			st.source = f'round_{self.project_state.flywheel_round}' if self.project_state.flywheel_round > 0 else 'annotator'
			st.confidences = confs
			st.updated_at = now_ts

			images_after[img_name] = snapshot_image_payload(self.information, img_name)
			states_after[img_name] = st.to_dict()

		self.history.push(HistoryAction(
			action_type='auto_annotate',
			label=f'Auto-Label ({len(results)} frames)',
			images_before=images_before,
			images_after=images_after,
			states_before=states_before,
			states_after=states_after,
		))
		self._queue_sort_prefs[STATUS_AI_SUGGESTED] = sort_mode
		self.sort_mode = sort_mode
		self._sync_sort_choice_ui()
		self.save_now()
		self.select_queue(STATUS_AI_SUGGESTED)
		self.flash(f'Auto-labeled {len(results)} frames. Press A to accept or edit directly.')

	# --- Helpers ---

	def current_image_name(self) -> Optional[str]:
		if not self.image_paths or not (0 <= self.current_image_id < len(self.image_paths)):
			return None
		return os.path.basename(self.image_paths[self.current_image_id])

	def current_image_path(self) -> Optional[str]:
		if not self.image_paths or not (0 <= self.current_image_id < len(self.image_paths)):
			return None
		return self.image_paths[self.current_image_id]

	def _get_image_record(self, name: str) -> dict:
		rec = self.information.get(name)
		if rec is None:
			return {'polygons': [], 'class_names': [], 'confidences': []}
		return rec

	def _ensure_image_record(self, name: str) -> dict:
		if name not in self.information:
			self.information[name] = {'polygons': [], 'class_names': []}
		return self.information[name]

	def _status_of(self, name: str) -> str:
		st = self.project_state.image_states.get(name)
		return st.status if st is not None else STATUS_PENDING

	def _sync_sort_choice_ui(self) -> None:
		for i, (k, _) in enumerate(SORT_CHOICES):
			if k == self.sort_mode:
				self.sort_choice.SetSelection(i)
				break

	def _ensure_diverse_order(self) -> None:
		if not self.image_paths:
			return
		# Recompute only if we have no ranks yet or images were added/removed
		on_disk_names = {os.path.basename(p) for p in self.image_paths}
		if self._diverse_rank and set(self._diverse_rank.keys()) == on_disk_names:
			return
		cache_dir = os.path.join(self.project_state.image_dir, '.ezannot_cache')
		if len(self.image_paths) >= 40:
			self.flash('Ordering images by visual diversity...')
			wx.YieldIfNeeded()
		ordered = compute_diverse_order(self.image_paths, cache_dir=cache_dir)
		self._diverse_rank = {os.path.basename(p): i for i, p in enumerate(ordered)}

	def _push_back_stack(self, path: Optional[str]) -> None:
		if not path:
			return
		if self._nav_back_stack and self._nav_back_stack[-1] == path:
			return
		self._nav_back_stack.append(path)
		if len(self._nav_back_stack) > 100:
			del self._nav_back_stack[:-100]

	def _queue_paths(self, queue_id: Optional[str] = None) -> list[str]:
		qid = queue_id or self.active_queue
		out = []
		for path in self.image_paths:
			name = os.path.basename(path)
			if self._status_of(name) != qid:
				continue
			if qid == STATUS_ANNOTATED and self.annotated_filters:
				rec = self._get_image_record(name)
				if not matches_class_count_filter(rec.get('class_names', []), self.annotated_filters):
					continue
			out.append(path)
		eff_sort = self.sort_mode if qid == self.active_queue else self._queue_sort_prefs.get(qid, SORT_FILENAME)
		if eff_sort == SORT_DIVERSE:
			self._ensure_diverse_order()
		return sort_queue_paths(out, self.project_state.image_states, eff_sort, diverse_rank=self._diverse_rank)

	def _select_initial_image(self) -> None:
		last_img = self.project_state.last_image
		if last_img:
			for idx, p in enumerate(self.image_paths):
				if os.path.basename(p) == last_img:
					self.active_queue = self._status_of(last_img)
					self.sort_mode = self._queue_sort_prefs.get(self.active_queue, SORT_FILENAME)
					self._sync_sort_choice_ui()
					self.current_image_id = idx
					self.load_current_image()
					return
		# Pick first non-empty queue in priority order
		for q in QUEUE_ORDER:
			self.active_queue = q
			self.sort_mode = self._queue_sort_prefs.get(q, SORT_FILENAME)
			self._sync_sort_choice_ui()
			qpaths = self._queue_paths(q)
			if qpaths:
				self.current_image_id = self.image_paths.index(qpaths[0])
				self.load_current_image()
				return
		self.refresh_ui()

	# --- Auto-save ---

	def mark_dirty(self) -> None:
		self._dirty = True
		self.sidebar.set_save_state('unsaved')
		if self._save_timer.IsRunning():
			self._save_timer.Stop()
		self._save_timer.StartOnce(500)

	def _on_autosave_timer(self, event) -> None:
		self.save_now()

	def save_now(self) -> None:
		if self._save_timer.IsRunning():
			self._save_timer.Stop()
		self.sidebar.set_save_state('saving')
		try:
			cur = self.current_image_name()
			if cur:
				self.project_state.last_image = cur
			self.project_state.last_queue = self.active_queue
			self.project_state.save(self.project_state.image_dir, self.information)
			RecentProjectsStore().record_project(self.project_state, total_images=len(self.image_paths))
			self._dirty = False
			self.sidebar.set_save_state('saved')
			if self.on_saved is not None:
				self.on_saved()
		except Exception as exc:
			self.sidebar.set_save_state('error')
			self.flash(f'Save error: {exc}')

	def _on_close(self, event) -> None:
		if self._save_timer.IsRunning():
			self._save_timer.Stop()
		if not self._closing_after_reset:
			self.save_now()
		self.sam2_service.unload()
		event.Skip()

	def flash(self, message: str) -> None:
		self.canvas.overlay_banner = message
		self.canvas.Refresh()

	# --- SAM2 lifecycle ---

	def _update_sam2_sidebar(self) -> None:
		has_model = bool(self.project_state.sam2_model_dir)
		if self.sam2_service.is_loaded:
			txt = f'SAM2: {self.sam2_service.model_name} ({self.sam2_service.device.upper()})'
		elif has_model:
			txt = f'SAM2: Ready ({os.path.basename(self.project_state.sam2_model_dir)})'
		else:
			txt = 'SAM2: Not configured'
		self.sidebar.set_sam2_status(txt, self.sam2_service.is_loaded, enabled=has_model)

	def ensure_sam2_loaded(self) -> bool:
		if self.sam2_service.is_loaded:
			return True
		model_dir = self.project_state.sam2_model_dir
		pt, cfg = _find_pt_yaml(model_dir)
		if not (pt and cfg and is_valid_sam2_checkpoint(pt)):
			# Auto-heal stale or Git LFS pointer paths to a real local checkpoint if available
			models = discover_sam2_models()
			if models:
				_, model_dir, pt, cfg = models[0]
				self.project_state.sam2_model_dir = model_dir
				self.mark_dirty()
				self._update_sam2_sidebar()
			else:
				self.flash('No valid SAM2 model configured. Use Polygon (P) or pick a SAM2 folder.')
				return False
		self.flash('Loading SAM2 model (once per session)…')
		wx.YieldIfNeeded()
		ok = self.sam2_service.load(cfg, pt, prefer_mps=True)
		self._update_sam2_sidebar()
		if not ok:
			wx.MessageBox(f'Failed to load SAM2:\n{self.sam2_service.last_error}', 'SAM2 Error', wx.OK | wx.ICON_ERROR)
			return False
		self.flash(f'SAM2 loaded on {self.sam2_service.device.upper()}. Click or drag a box!')
		return True

	def toggle_sam2(self) -> None:
		if self.sam2_service.is_loaded:
			self.sam2_service.unload()
			self._update_sam2_sidebar()
			self.flash('SAM2 unloaded from memory.')
		else:
			if self.ensure_sam2_loaded():
				p = self.current_image_path()
				if p:
					self.sam2_service.set_image(p)
					self._prefetch_next()
		self.canvas.SetFocus()

	def _prefetch_next(self) -> None:
		if not self.sam2_service.is_loaded:
			return
		nxt = self._next_path_in_queue()
		if nxt:
			self.sam2_service.prefetch_async(nxt)

	# --- Image loading & queue navigation ---

	def load_current_image(self) -> None:
		path = self.current_image_path()
		self._clear_draft()
		if path is None:
			self.canvas.clear_image(banner=f'No images in {STATUS_LABELS.get(self.active_queue, self.active_queue)}.')
			self.refresh_ui()
			return
		name = os.path.basename(path)
		self._queue_last_path[self.active_queue] = path
		self.project_state.last_image = name
		self.project_state.last_queue = self.active_queue
		self.canvas.set_image(name, path, auto_fit=True)
		self.canvas.active_class_name = self.active_class_name
		self.canvas.overlay_banner = ''
		if self.sam2_service.is_loaded:
			self.sam2_service.set_image(path)
			self._prefetch_next()
		self.refresh_ui()

	def _next_path_in_queue(self) -> Optional[str]:
		cur_path = self.current_image_path()
		qpaths = self._queue_paths()
		if cur_path in qpaths:
			idx = qpaths.index(cur_path)
			return qpaths[idx + 1] if idx < len(qpaths) - 1 else None
		return qpaths[0] if qpaths else None

	def _prev_path_in_queue(self) -> Optional[str]:
		cur_path = self.current_image_path()
		qpaths = self._queue_paths()
		if cur_path in qpaths:
			idx = qpaths.index(cur_path)
			return qpaths[idx - 1] if idx > 0 else None
		return qpaths[-1] if qpaths else None

	def navigate_next(self) -> None:
		cur = self.current_image_path()
		nxt = self._next_path_in_queue()
		if nxt is not None:
			self._push_back_stack(cur)
			self.current_image_id = self.image_paths.index(nxt)
			self.load_current_image()
			self.mark_dirty()
		else:
			self.flash(f'End of {STATUS_LABELS[self.active_queue]} queue.')
		self.canvas.SetFocus()

	def navigate_prev(self) -> None:
		prv = self._prev_path_in_queue()
		# If current frame left the top of the queue (e.g. just annotated it and advanced),
		# jump straight back to that previous frame via the history stack.
		if self._nav_back_stack:
			top = self._nav_back_stack[-1]
			if top in self.image_paths and (prv is None or top != prv):
				if self._status_of(os.path.basename(top)) != self.active_queue:
					self._nav_back_stack.pop()
					self.active_queue = self._status_of(os.path.basename(top))
					self.sort_mode = self._queue_sort_prefs.get(self.active_queue, SORT_FILENAME)
					self._sync_sort_choice_ui()
					self.current_image_id = self.image_paths.index(top)
					self.load_current_image()
					self.mark_dirty()
					self.canvas.SetFocus()
					return
				if prv is None:
					self._nav_back_stack.pop()
					self.current_image_id = self.image_paths.index(top)
					self.load_current_image()
					self.mark_dirty()
					self.canvas.SetFocus()
					return
		if prv is not None:
			self.current_image_id = self.image_paths.index(prv)
			self.load_current_image()
			self.mark_dirty()
		self.canvas.SetFocus()

	def select_queue(self, qid: str) -> None:
		cur_path = self.current_image_path()
		if cur_path:
			self._queue_last_path[self.active_queue] = cur_path
		self.active_queue = qid
		self.sort_mode = self._queue_sort_prefs.get(qid, SORT_FILENAME)
		self._sync_sort_choice_ui()
		qpaths = self._queue_paths(qid)
		last = self._queue_last_path.get(qid)
		if last in qpaths:
			self.current_image_id = self.image_paths.index(last)
			self.load_current_image()
		elif qpaths:
			self.current_image_id = self.image_paths.index(qpaths[0])
			self.load_current_image()
		else:
			self.canvas.clear_image(banner=f'No images in {STATUS_LABELS[qid]}.')
			self.refresh_ui()
		self.mark_dirty()
		self.canvas.SetFocus()

	def open_queue_list(self, qid: str) -> None:
		qpaths = self._queue_paths(qid)
		dlg = QueueListDialog(self, STATUS_LABELS[qid], qpaths, image_states=self.project_state.image_states)
		if dlg.ShowModal() == wx.ID_OK and dlg.selected_path:
			self.active_queue = qid
			self.current_image_id = self.image_paths.index(dlg.selected_path)
			self.load_current_image()
		dlg.Destroy()
		self.canvas.SetFocus()

	def open_annotated_filter(self, event) -> None:
		max_counts = {c: 0 for c in self.project_state.class_names}
		for p in self.image_paths:
			name = os.path.basename(p)
			if self._status_of(name) != STATUS_ANNOTATED:
				continue
			rec = self._get_image_record(name)
			local: dict[str, int] = {}
			for c in rec.get('class_names', []):
				local[c] = local.get(c, 0) + 1
			for c, cnt in local.items():
				if cnt > max_counts.get(c, 0):
					max_counts[c] = cnt
		dlg = AnnotatedFilterDialog(self, sorted(self.project_state.class_names), max_counts, self.annotated_filters)
		if dlg.ShowModal() == wx.ID_OK and dlg.result_filters is not None:
			self.annotated_filters = dlg.result_filters
			self.refresh_ui()
		dlg.Destroy()
		self.canvas.SetFocus()

	def _on_sort_changed(self, event) -> None:
		sel = self.sort_choice.GetSelection()
		if 0 <= sel < len(SORT_CHOICES):
			self.sort_mode = SORT_CHOICES[sel][0]
			self._queue_sort_prefs[self.active_queue] = self.sort_mode
			if self.sort_mode == SORT_DIVERSE:
				self._ensure_diverse_order()
		self.refresh_ui()
		self.canvas.SetFocus()

	# --- UI Refresh ---

	def refresh_ui(self) -> None:
		names_on_disk = [os.path.basename(p) for p in self.image_paths]
		counts = self.project_state.status_counts(names_on_disk)

		for qid, btn in self.queue_buttons.items():
			if qid == STATUS_ANNOTATED and self.annotated_filters:
				matched = len(self._queue_paths(STATUS_ANNOTATED))
				btn.SetLabel(f'{STATUS_LABELS[qid]} ({matched}/{counts[qid]})')
			else:
				btn.SetLabel(f'{STATUS_LABELS[qid]} ({counts[qid]})')
			btn.SetValue(qid == self.active_queue)

		cur_name = self.current_image_name()
		cur_path = self.current_image_path()
		qpaths = self._queue_paths()
		if cur_name and cur_path in qpaths:
			pos = qpaths.index(cur_path) + 1
			self.lbl_filename.SetLabel(f'{cur_name}   ({pos} / {len(qpaths)} in {STATUS_LABELS[self.active_queue]})')
		elif cur_name:
			self.lbl_filename.SetLabel(f'{cur_name}   ({STATUS_LABELS[self._status_of(cur_name)]})')
		else:
			self.lbl_filename.SetLabel('No image selected')

		verified = counts[STATUS_ANNOTATED] + counts[STATUS_NO_SUBJECT]
		total = len(self.image_paths)
		self.lbl_progress.SetLabel(f'Verified: {verified} / {total}')
		self.progress_gauge.SetRange(max(1, total))
		self.progress_gauge.SetValue(min(verified, max(1, total)))

		self.btn_undo.Enable(self.history.can_undo or bool(self.fg_points or self.bg_points or self.draft_polygon))
		self.btn_redo.Enable(self.history.can_redo)
		self.btn_prev.Enable(self._prev_path_in_queue() is not None or bool(self._nav_back_stack))
		self.btn_next.Enable(self._next_path_in_queue() is not None)

		cur_status = self._status_of(cur_name) if cur_name else STATUS_PENDING
		self.btn_accept.Enable(cur_name is not None and cur_status == STATUS_AI_SUGGESTED)
		self.btn_no_subj.Enable(cur_name is not None)
		self.btn_review.Enable(cur_name is not None)
		self.btn_review.SetLabel('✓ Done Review' if cur_status == STATUS_REVIEW else 'Review (R)')

		if cur_name:
			rec = self._get_image_record(cur_name)
			polys = rec.get('polygons', [])
			cls_names = rec.get('class_names', [])
			confs = rec.get('confidences', [])
			has_ai = bool(confs)
			self.canvas.active_class_name = self.active_class_name
			self.canvas.set_annotations(
				polys,
				cls_names,
				self.project_state.color_map,
				confidences=confs,
				confidence_threshold=self.confidence_threshold if has_ai else 0.0,
			)
			self.sidebar.set_instances(cls_names, confs, self.canvas.selected_poly_idx)
			self.sidebar.set_ai_confidence(self.confidence_threshold, has_ai)
			self._refresh_sidebar_classes()
		else:
			self.canvas.set_annotations([], [], self.project_state.color_map)
			self.sidebar.set_instances([], [], None)
			self.sidebar.set_ai_confidence(0.0, False)

	def _refresh_sidebar_classes(self) -> None:
		counts: dict[str, int] = {}
		cur = self.current_image_name()
		if cur:
			for c in self._get_image_record(cur).get('class_names', []):
				counts[c] = counts.get(c, 0) + 1
		self.sidebar.set_classes(self.project_state.classes, self.active_class_name, counts)

	# --- Tool & Class Actions ---

	def set_tool(self, tool_id: str) -> None:
		self.canvas.set_tool(tool_id)
		self.sidebar.set_tool(tool_id)
		if tool_id in (TOOL_SAM_CLICK, TOOL_SAM_BOX) and not self.sam2_service.is_loaded and self.project_state.sam2_model_dir:
			self.ensure_sam2_loaded()
			p = self.current_image_path()
			if p and self.sam2_service.is_loaded:
				self.sam2_service.set_image(p)
				self._prefetch_next()
		self.canvas.SetFocus()

	def set_active_class(self, class_name: str) -> None:
		if class_name not in self.project_state.class_names:
			return
		self.active_class_name = class_name
		self.canvas.active_class_name = class_name
		self._refresh_sidebar_classes()
		self.canvas.Refresh()
		self.canvas.SetFocus()

	def add_class_inline(self, name: str) -> None:
		try:
			spec = self.project_state.add_class(name)
			self.active_class_name = spec.name
			self.mark_dirty()
			self.refresh_ui()
		except ValueError as exc:
			wx.MessageBox(str(exc), 'Invalid Class', wx.OK | wx.ICON_ERROR)

	def pick_class_color(self, class_name: str) -> None:
		cmap = self.project_state.color_map
		if class_name not in cmap:
			return
		dlg = ColorPicker(self, f'Color for {class_name}', [class_name, cmap[class_name]])
		if dlg.ShowModal() == wx.ID_OK:
			r, g, b, _ = dlg.color_picker.GetColour()
			self.project_state.add_class(class_name, color=(int(r), int(g), int(b)))
			self.mark_dirty()
			self.refresh_ui()
		dlg.Destroy()

	def edit_class_dialog(self, class_name: str) -> None:
		spec = self.project_state.get_class(class_name)
		if spec is None:
			return
		has_model = bool(self.project_state.active_annotator_dir) or self.project_state.flywheel_round > 0
		dlg = ClassEditDialog(
			self,
			spec,
			can_delete=len(self.project_state.classes) > 1,
			has_trained_model=has_model,
		)
		if dlg.ShowModal() != wx.ID_OK:
			dlg.Destroy()
			self.canvas.SetFocus()
			return
		action = dlg.action
		new_name = dlg.new_name
		new_color = dlg.new_color
		new_min = dlg.new_min_count
		new_max = dlg.new_max_count
		dlg.Destroy()

		if action == 'delete':
			n_objs = sum(
				rec.get('class_names', []).count(class_name)
				for rec in self.information.values()
			)
			if n_objs > 0:
				confirm = wx.MessageBox(
					f'Delete class "{class_name}" and its {n_objs} labeled object(s) across the project?',
					'Delete Class',
					wx.YES_NO | wx.ICON_WARNING,
				)
				if confirm != wx.YES:
					self.canvas.SetFocus()
					return
			try:
				removed = self.project_state.delete_class(class_name, self.information, delete_polygons=True)
				if self.active_class_name == class_name and self.project_state.class_names:
					self.active_class_name = self.project_state.class_names[0]
				self.annotated_filters.pop(class_name, None)
				self.mark_dirty()
				self.refresh_ui()
				self.flash(f'Deleted class "{class_name}" ({removed} object(s) removed).')
			except ValueError as exc:
				wx.MessageBox(str(exc), 'Cannot Delete Class', wx.OK | wx.ICON_ERROR)
		elif action == 'save':
			try:
				if new_name != class_name:
					self.project_state.rename_class(class_name, new_name, self.information)
					if self.active_class_name == class_name:
						self.active_class_name = new_name
					if class_name in self.annotated_filters:
						self.annotated_filters[new_name] = self.annotated_filters.pop(class_name)
				target = self.project_state.get_class(new_name)
				if target is not None:
					target.color = new_color
					target.min_count = new_min
					target.max_count = new_max
				self.mark_dirty()
				self.refresh_ui()
				self.flash(f'Updated class "{new_name}".')
			except ValueError as exc:
				wx.MessageBox(str(exc), 'Invalid Class Name', wx.OK | wx.ICON_ERROR)
		self.canvas.SetFocus()

	# --- Undo / Redo helpers ---

	def _record_single_action(self, action_type: str, label: str, image_name: str, mutate_fn: Callable[[], None]) -> None:
		img_before = snapshot_image_payload(self.information, image_name)
		st_before = self.project_state.ensure_image_state(image_name).to_dict()
		mutate_fn()
		self.project_state.ensure_image_state(image_name).updated_at = utc_now_iso()
		img_after = snapshot_image_payload(self.information, image_name)
		st_after = self.project_state.ensure_image_state(image_name).to_dict()
		self.history.push(HistoryAction(
			action_type=action_type,
			label=label,
			images_before={image_name: img_before},
			images_after={image_name: img_after},
			states_before={image_name: st_before},
			states_after={image_name: st_after},
			active_image=image_name,
			active_queue=self.active_queue,
		))
		self.mark_dirty()
		self.refresh_ui()

	def undo(self) -> None:
		# While drafting with SAM2, undo the last prompt point first!
		if self.fg_points or self.bg_points:
			if self.fg_points:
				self.fg_points.pop()
			elif self.bg_points:
				self.bg_points.pop()
			if self.fg_points or self.bg_points or self.draft_box is not None:
				self._rerun_sam2_preview()
			else:
				self._clear_draft()
			self.refresh_ui()
			return
		if self.draft_polygon and self.canvas.tool == TOOL_POLYGON:
			self.draft_polygon.pop()
			self._sync_draft()
			return

		action = self.history.undo()
		if action is None:
			return
		for name, payload in action.images_before.items():
			apply_image_payload(self.information, name, payload)
		for name, st_dict in action.states_before.items():
			self.project_state.image_states[name] = ImageState.from_dict(st_dict)
		self.mark_dirty()
		self.refresh_ui()
		self.flash(f'Undone: {action.label}')

	def redo(self) -> None:
		action = self.history.redo()
		if action is None:
			return
		for name, payload in action.images_after.items():
			apply_image_payload(self.information, name, payload)
		for name, st_dict in action.states_after.items():
			self.project_state.image_states[name] = ImageState.from_dict(st_dict)
		self.mark_dirty()
		self.refresh_ui()
		self.flash(f'Redone: {action.label}')

	# --- Drafting & SAM2 callbacks ---

	def _clear_draft(self) -> None:
		self.draft_polygon = []
		self.fg_points = []
		self.bg_points = []
		self.draft_box = None
		self.draft_mask_score = None
		self._sync_draft()

	def _sync_draft(self) -> None:
		self.canvas.set_draft(
			self.draft_polygon,
			self.fg_points,
			self.bg_points,
			self.draft_box,
			self.draft_mask_score,
		)

	def _rerun_sam2_preview(self) -> None:
		path = self.current_image_path()
		if not path or not self.ensure_sam2_loaded():
			return
		poly, _, score = self.sam2_service.predict_points(
			path,
			fg_points=self.fg_points,
			bg_points=self.bg_points,
			box_xyxy=self.draft_box,
			epsilon_ratio=self.epsilon_ratio,
		)
		self.draft_polygon = poly
		self.draft_mask_score = score if poly else None
		self._sync_draft()
		self.refresh_ui()

	def _on_sam_click(self, ix: int, iy: int, is_fg: bool) -> None:
		if not self.ensure_sam2_loaded():
			return
		if is_fg:
			self.fg_points.append((ix, iy))
		else:
			self.bg_points.append((ix, iy))
		self._rerun_sam2_preview()

	def _on_sam_box(self, box_xyxy: tuple[int, int, int, int]) -> None:
		if not self.ensure_sam2_loaded():
			return
		self.fg_points = []
		self.bg_points = []
		self.draft_box = box_xyxy
		self._rerun_sam2_preview()

	def _on_polygon_click(self, ix: int, iy: int) -> None:
		self.draft_polygon.append((ix, iy))
		self._sync_draft()
		self.refresh_ui()

	def _on_polygon_pop(self) -> None:
		if self.draft_polygon:
			self.draft_polygon.pop()
			self._sync_draft()
			self.refresh_ui()

	def commit_draft(self) -> None:
		name = self.current_image_name()
		if not name:
			return
		pts = normalize_open_polygon(self.draft_polygon)
		if len(pts) < 3:
			return

		def _mutate():
			rec = self._ensure_image_record(name)
			rec['polygons'].append(pts)
			rec['class_names'].append(self.active_class_name)
			st = self.project_state.ensure_image_state(name)
			st.status = STATUS_ANNOTATED
			st.source = 'human'
			if rec.get('confidences'):
				rec['confidences'].append(1.0)
				st.confidences = list(rec['confidences'])

		self._clear_draft()
		self._record_single_action('commit', f'Add {self.active_class_name}', name, _mutate)
		self.flash(f'Added {self.active_class_name}. Press → for next, or click another object.')

	# --- Polygon & Vertex editing ---

	def _on_canvas_selection_changed(self, poly_idx: Optional[int]) -> None:
		cur = self.current_image_name()
		if not cur:
			return
		rec = self._get_image_record(cur)
		self.sidebar.set_instances(rec.get('class_names', []), rec.get('confidences', []), poly_idx)

	def _on_sidebar_instance_selected(self, poly_idx: Optional[int]) -> None:
		self.canvas.selected_poly_idx = poly_idx
		self.canvas.Refresh()
		self.canvas.SetFocus()

	def delete_polygon(self, poly_idx: int) -> None:
		name = self.current_image_name()
		if not name:
			return
		rec = self._get_image_record(name)
		if not (0 <= poly_idx < len(rec.get('polygons', []))):
			return

		def _mutate():
			r = self._ensure_image_record(name)
			r['polygons'].pop(poly_idx)
			r['class_names'].pop(poly_idx)
			if poly_idx < len(r.get('confidences', [])):
				r['confidences'].pop(poly_idx)
			st = self.project_state.ensure_image_state(name)
			st.confidences = list(r.get('confidences', []))
			if not r['polygons']:
				st.status = STATUS_PENDING
			elif st.status == STATUS_AI_SUGGESTED:
				st.status = STATUS_ANNOTATED
			self.canvas.selected_poly_idx = None

		self._record_single_action('delete', 'Delete object', name, _mutate)
		self.flash('Deleted object (Ctrl+Z to undo).')

	def delete_selected_instance(self) -> None:
		if self.canvas.selected_poly_idx is not None:
			self.delete_polygon(self.canvas.selected_poly_idx)

	def reclassify_selected_instance(self, new_class: Optional[str] = None) -> None:
		name = self.current_image_name()
		idx = self.canvas.selected_poly_idx
		target_cls = new_class or self.active_class_name
		if not name or idx is None or target_cls not in self.project_state.class_names:
			return
		rec = self._get_image_record(name)
		if not (0 <= idx < len(rec.get('class_names', []))):
			return

		def _mutate():
			r = self._ensure_image_record(name)
			r['class_names'][idx] = target_cls
			st = self.project_state.ensure_image_state(name)
			if st.status == STATUS_AI_SUGGESTED:
				st.status = STATUS_ANNOTATED

		self._record_single_action('reclass', f'Reclassify → {target_cls}', name, _mutate)
		self.flash(f'Reclassified #{idx + 1} → {target_cls}')

	def _on_begin_vertex_drag(self, poly_idx: int) -> None:
		name = self.current_image_name()
		if not name:
			return
		self._vertex_drag_before = snapshot_image_payload(self.information, name)
		self._vertex_drag_state_before = self.project_state.ensure_image_state(name).to_dict()

	def _on_end_vertex_drag(self, poly_idx: int, moved: bool) -> None:
		name = self.current_image_name()
		if not name or not moved or self._vertex_drag_before is None:
			self._vertex_drag_before = None
			self._vertex_drag_state_before = None
			return
		st = self.project_state.ensure_image_state(name)
		if st.status == STATUS_AI_SUGGESTED:
			st.status = STATUS_ANNOTATED
		st.updated_at = utc_now_iso()
		self.history.push(HistoryAction(
			action_type='vertex_drag',
			label='Edit vertices',
			images_before={name: self._vertex_drag_before},
			images_after={name: snapshot_image_payload(self.information, name)},
			states_before={name: self._vertex_drag_state_before},
			states_after={name: st.to_dict()},
			active_image=name,
			active_queue=self.active_queue,
		))
		self._vertex_drag_before = None
		self._vertex_drag_state_before = None
		self.mark_dirty()
		self.refresh_ui()

	def insert_vertex(self, poly_idx: int, after_idx: int, pt: tuple[int, int]) -> None:
		name = self.current_image_name()
		if not name:
			return
		rec = self._get_image_record(name)
		if not (0 <= poly_idx < len(rec.get('polygons', []))):
			return

		def _mutate():
			r = self._ensure_image_record(name)
			poly = normalize_open_polygon(r['polygons'][poly_idx])
			poly.insert(after_idx + 1, pt)
			r['polygons'][poly_idx] = poly

		self._record_single_action('insert_vertex', 'Add vertex', name, _mutate)

	def delete_vertex(self, poly_idx: int, vert_idx: int) -> None:
		name = self.current_image_name()
		if not name:
			return
		rec = self._get_image_record(name)
		if not (0 <= poly_idx < len(rec.get('polygons', []))):
			return
		if len(normalize_open_polygon(rec['polygons'][poly_idx])) <= 3:
			self.flash('A polygon needs at least 3 points.')
			return

		def _mutate():
			r = self._ensure_image_record(name)
			poly = normalize_open_polygon(r['polygons'][poly_idx])
			poly.pop(vert_idx)
			r['polygons'][poly_idx] = poly

		self._record_single_action('delete_vertex', 'Delete vertex', name, _mutate)

	# --- Queue & Flywheel review actions ---

	def _on_confidence_changed(self, threshold: float) -> None:
		self.confidence_threshold = float(threshold)
		self.canvas.confidence_threshold = self.confidence_threshold
		self.canvas.Refresh()

	def accept_current_ai(self) -> None:
		name = self.current_image_name()
		cur_path = self.current_image_path()
		if not name or self._status_of(name) != STATUS_AI_SUGGESTED:
			return
		nxt = self._next_path_in_queue()
		thresh = self.confidence_threshold

		def _mutate():
			r = self._ensure_image_record(name)
			p, c, s = filter_predictions_by_threshold(
				r.get('polygons', []),
				r.get('class_names', []),
				r.get('confidences', []),
				thresh,
			)
			r['polygons'] = p
			r['class_names'] = c
			r.pop('confidences', None)
			st = self.project_state.ensure_image_state(name)
			st.status = STATUS_ANNOTATED if p else STATUS_NO_SUBJECT
			st.source = 'human_verified'
			st.confidences = []

		self._record_single_action('accept_ai', 'Accept AI prediction', name, _mutate)
		if nxt is not None:
			self._push_back_stack(cur_path)
			self.current_image_id = self.image_paths.index(nxt)
			self.load_current_image()
		else:
			self.flash('AI-Suggested queue complete!')

	def mark_no_subject_and_next(self) -> None:
		name = self.current_image_name()
		cur_path = self.current_image_path()
		if not name:
			return
		nxt = self._next_path_in_queue()

		def _mutate():
			self.information[name] = {'polygons': [], 'class_names': []}
			st = self.project_state.ensure_image_state(name)
			st.status = STATUS_NO_SUBJECT
			st.source = 'human'
			st.confidences = []

		self._clear_draft()
		self._record_single_action('no_subject', 'Mark No Subject', name, _mutate)
		if nxt is not None:
			self._push_back_stack(cur_path)
			self.current_image_id = self.image_paths.index(nxt)
			self.load_current_image()
		else:
			self.flash('Marked as No Subject.')

	def toggle_review_flag(self, force_done: bool = False) -> None:
		name = self.current_image_name()
		cur_path = self.current_image_path()
		if not name:
			return
		cur_status = self._status_of(name)
		nxt = self._next_path_in_queue()

		def _mutate():
			st = self.project_state.ensure_image_state(name)
			rec = self._get_image_record(name)
			if cur_status == STATUS_REVIEW or force_done:
				st.status = STATUS_ANNOTATED if rec.get('polygons') else STATUS_PENDING
			else:
				st.status = STATUS_REVIEW

		label = 'Finish Review' if cur_status == STATUS_REVIEW else 'Flag for Review'
		self._record_single_action('review_flag', label, name, _mutate)
		if nxt is not None and cur_status != STATUS_REVIEW:
			self._push_back_stack(cur_path)
			self.current_image_id = self.image_paths.index(nxt)
			self.load_current_image()

	# --- Copy / Paste polygons across frames ---

	def copy_annotations(self) -> None:
		name = self.current_image_name()
		if not name:
			return
		rec = self._get_image_record(name)
		if not rec.get('polygons'):
			self.flash('No objects to copy on this image.')
			return
		self.clipboard_payload = copy.deepcopy(rec)
		self.flash(f'Copied {len(rec["polygons"])} object(s).')

	def paste_annotations(self) -> None:
		name = self.current_image_name()
		if not name or not self.clipboard_payload:
			return

		def _mutate():
			r = self._ensure_image_record(name)
			r['polygons'].extend(copy.deepcopy(self.clipboard_payload.get('polygons', [])))
			r['class_names'].extend(copy.deepcopy(self.clipboard_payload.get('class_names', [])))
			st = self.project_state.ensure_image_state(name)
			st.status = STATUS_ANNOTATED
			st.source = 'human'

		self._record_single_action('paste', 'Paste objects', name, _mutate)
		self.flash(f'Pasted {len(self.clipboard_payload.get("polygons", []))} object(s).')

	# --- Keyboard shortcuts ---

	def on_key_up(self, event):
		if event.GetKeyCode() == wx.WXK_SPACE:
			self.canvas.set_space_pan(False)
		event.Skip()

	def on_key_press(self, event):
		focus = wx.Window.FindFocus()
		if isinstance(focus, (wx.TextCtrl, wx.SearchCtrl)):
			event.Skip()
			return

		key = event.GetKeyCode()
		cmd = event.CmdDown() or event.ControlDown()
		shift = event.ShiftDown()

		if cmd and key in (ord('Z'), ord('z')):
			self.redo() if shift else self.undo()
			return
		if cmd and key in (ord('Y'), ord('y')):
			self.redo()
			return
		if cmd and key in (ord('S'), ord('s')):
			self.save_now()
			self.flash('Project saved.')
			return
		if cmd and key in (ord('C'), ord('c')):
			self.copy_annotations()
			return
		if cmd and key in (ord('V'), ord('v')):
			self.paste_annotations()
			return

		if key == wx.WXK_SPACE:
			self.canvas.set_space_pan(True)
			return
		if key in (wx.WXK_RETURN, wx.WXK_NUMPAD_ENTER) or (not cmd and key in (ord('C'), ord('c'))):
			self.commit_draft()
			return
		if key == wx.WXK_ESCAPE:
			self._clear_draft()
			self.canvas.selected_poly_idx = None
			self.refresh_ui()
			return
		if key in (wx.WXK_BACK, wx.WXK_DELETE):
			self.delete_selected_instance()
			return
		if key == wx.WXK_RIGHT or key in (ord('E'), ord('e')):
			self.navigate_next()
			return
		if key == wx.WXK_LEFT or key in (ord('Q'), ord('q')):
			self.navigate_prev()
			return
		if key in (ord('S'), ord('s')):
			self.set_tool(TOOL_SAM_CLICK)
			return
		if key in (ord('B'), ord('b')):
			self.set_tool(TOOL_SAM_BOX)
			return
		if key in (ord('P'), ord('p')):
			self.set_tool(TOOL_POLYGON)
			return
		if key in (ord('V'), ord('v')) or key == wx.WXK_SHIFT:
			new_tool = TOOL_SAM_CLICK if (key == wx.WXK_SHIFT and self.canvas.tool == TOOL_EDIT) else TOOL_EDIT
			self.set_tool(new_tool)
			return
		if key in (ord('A'), ord('a')):
			self.accept_current_ai()
			return
		if key in (ord('N'), ord('n')):
			self.mark_no_subject_and_next()
			return
		if key in (ord('R'), ord('r')):
			self.toggle_review_flag(force_done=shift)
			return
		if key in (ord('L'), ord('l')):
			self.canvas.show_labels = not self.canvas.show_labels
			self.canvas.Refresh()
			return
		if key == ord('0'):
			self.canvas.fit_to_view()
			return
		if key == ord('['):
			self.epsilon_ratio = max(0.0005, self.epsilon_ratio / 1.4)
			self.sidebar.set_epsilon_ratio(self.epsilon_ratio)
			if self.fg_points or self.draft_box is not None:
				self._rerun_sam2_preview()
			return
		if key == ord(']'):
			self.epsilon_ratio = min(0.03, self.epsilon_ratio * 1.4)
			self.sidebar.set_epsilon_ratio(self.epsilon_ratio)
			if self.fg_points or self.draft_box is not None:
				self._rerun_sam2_preview()
			return
		if ord('1') <= key <= ord('9'):
			idx = key - ord('1')
			names = self.project_state.class_names
			if idx < len(names):
				if self.canvas.selected_poly_idx is not None:
					self.reclassify_selected_instance(names[idx])
				else:
					self.set_active_class(names[idx])
			return
		event.Skip()

	# --- Misc ---

	def _show_filename_info(self, event):
		dlg = wx.Dialog(self, title='About LabGym filenames')
		s = wx.BoxSizer(wx.VERTICAL)
		t = wx.StaticText(dlg, label=FILENAME_INFO_TEXT)
		t.Wrap(380)
		s.Add(t, 0, wx.ALL, 16)
		s.Add(wx.Button(dlg, wx.ID_OK, label='OK'), 0, wx.ALIGN_RIGHT | wx.RIGHT | wx.BOTTOM, 16)
		dlg.SetSizer(s)
		dlg.Fit()
		dlg.CentreOnParent()
		dlg.ShowModal()
		dlg.Destroy()
		self.canvas.SetFocus()

	def on_project_info_click(self, event):
		self.save_now()
		dlg = ProjectInfoDialog(self, self.project_state)
		dlg.ShowModal()
		did_reset = dlg.did_reset
		dlg.Destroy()
		if did_reset:
			self._closing_after_reset = True
			if self.on_saved is not None:
				self.on_saved()
			self.Close()
			return
		self.canvas.SetFocus()

	def on_export_click(self, event):
		from .gui_flywheel import LabGymExportDialog
		self.save_now()
		dlg = LabGymExportDialog(self, self.project_state, self.information, self.image_paths)
		dlg.ShowModal()
		dlg.Destroy()
		self.save_now()
		self.canvas.SetFocus()


class PanelLv2_ImageSampler(wx.Panel):
	"""Ported from Bobby's feat/interactive-edit: non-destructive pool -> dataset sampler."""

	_BTN_SIZE = (280, 38)

	def __init__(self, parent):
		super().__init__(parent)
		self.image_pool_dir = None
		self.dataset_dir = None
		self.n_samples = 100
		self.seed = 42
		self._running = False
		self._build_ui()

	def _build_ui(self):
		box = wx.BoxSizer(wx.VERTICAL)

		def add_row(label, cb, initial):
			row = wx.BoxSizer(wx.HORIZONTAL)
			btn = wx.Button(self, label=label, size=self._BTN_SIZE)
			btn.Bind(wx.EVT_BUTTON, cb)
			txt = wx.StaticText(self, label=initial)
			row.Add(btn, 0, wx.RIGHT, 12)
			row.Add(txt, 1, wx.ALIGN_CENTER_VERTICAL)
			box.Add(row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 12)
			return btn, txt

		self.btn_pool, self.txt_pool = add_row('Select Image Pool Folder', self._pick_pool, 'Pool: (not selected)')
		self.btn_ds, self.txt_ds = add_row('Select Dataset Folder', self._pick_ds, 'Dataset: (not selected)')
		self.lbl_elig = wx.StaticText(self, label='Eligible images: -')
		box.Add(self.lbl_elig, 0, wx.LEFT | wx.TOP, 14)
		self.btn_n, self.txt_n = add_row('Number of Images to Sample', self._set_n, 'N: 100')
		self.btn_seed, self.txt_seed = add_row('Random Seed', self._set_seed, 'Seed: 42')

		self.btn_run = wx.Button(self, label='Sample Images into Dataset', size=(280, 40))
		self.btn_run.Bind(wx.EVT_BUTTON, self._run)
		box.Add(self.btn_run, 0, wx.ALIGN_RIGHT | wx.ALL, 20)
		self.gauge = wx.Gauge(self, range=1, size=(-1, 16))
		box.Add(self.gauge, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)
		self.SetSizer(box)

	def _refresh(self):
		stats = image_sampler_directory_stats(self.image_pool_dir or '', self.dataset_dir or '')
		self.txt_pool.SetLabel(f'{self.image_pool_dir} ({stats["pool_count"]} images)' if self.image_pool_dir else 'Pool: (not selected)')
		self.txt_ds.SetLabel(f'{self.dataset_dir} ({stats["dataset_image_count"]} already present)' if self.dataset_dir else 'Dataset: (not selected)')
		self.lbl_elig.SetLabel(f'Eligible to sample: {stats["eligible_count"]}')
		self.txt_n.SetLabel(f'N: {self.n_samples}')
		self.txt_seed.SetLabel(f'Seed: {self.seed}')

	def _pick_pool(self, e):
		d = wx.DirDialog(self, 'Select image pool folder')
		if d.ShowModal() == wx.ID_OK:
			self.image_pool_dir = d.GetPath()
			self._refresh()
		d.Destroy()

	def _pick_ds(self, e):
		d = wx.DirDialog(self, 'Select dataset folder')
		if d.ShowModal() == wx.ID_OK:
			self.dataset_dir = d.GetPath()
			self._refresh()
		d.Destroy()

	def _set_n(self, e):
		d = wx.NumberEntryDialog(self, 'Images to copy:', 'Count:', 'Sample N', self.n_samples, 1, 1000000)
		if d.ShowModal() == wx.ID_OK:
			self.n_samples = int(d.GetValue())
			self._refresh()
		d.Destroy()

	def _set_seed(self, e):
		d = wx.NumberEntryDialog(self, 'Random seed:', 'Seed:', 'Random Seed', self.seed, -2147483648, 2147483647)
		if d.ShowModal() == wx.ID_OK:
			self.seed = int(d.GetValue())
			self._refresh()
		d.Destroy()

	def _run(self, e):
		if self._running or not self.image_pool_dir or not self.dataset_dir:
			wx.MessageBox('Select both pool and dataset folders first.', 'Image Sampler', wx.OK | wx.ICON_WARNING)
			return
		self._running = True
		self.btn_run.Enable(False)

		def _worker():
			try:
				res = sample_from_pool(
					self.image_pool_dir,
					self.dataset_dir,
					self.n_samples,
					self.seed,
					progress_callback=lambda c, t, _: wx.CallAfter(lambda: (self.gauge.SetRange(max(1, t)), self.gauge.SetValue(c))),
				)
				wx.CallAfter(self._done, res, None)
			except Exception as exc:
				wx.CallAfter(self._done, None, exc)

		threading.Thread(target=_worker, daemon=True).start()

	def _done(self, res, err):
		self._running = False
		self.btn_run.Enable(True)
		if err is not None:
			wx.MessageBox(str(err), 'Error', wx.OK | wx.ICON_ERROR)
		else:
			msg = f'Copied {res["copied"]} of {res["requested"]} requested ({res["available"]} eligible).'
			if res.get('warning'):
				msg += '\n' + res['warning']
			wx.MessageBox(msg, 'Image Sampler Complete', wx.OK | wx.ICON_INFORMATION)
		self._refresh()


class PanelLv2_AutoAnnotation(wx.Panel):
	"""Standalone batch Auto-Annotate panel (kept for backward compatibility)."""

	def __init__(self, parent):
		super().__init__(parent)
		self.notebook = parent
		self.path_to_images = None
		self.path_to_annotator = None
		self.object_kinds = None
		self.detection_threshold = {}
		self.filters = {}
		self.sliding = False
		self.overlap_ratio = 0.2
		self.display_window()

	def display_window(self):
		boxsizer = wx.BoxSizer(wx.VERTICAL)
		for label, handler, attr, default in [
			('Select the image(s)\nto annotate', self.select_images, 'text_input', 'None.'),
			('Select a trained Annotator\nfor automatic annotation', self.select_model, 'text_model', 'None.'),
			('Specify the filters to\nexclude unwanted annotations', self.specify_filters, 'text_filters', 'Default: None'),
		]:
			row = wx.BoxSizer(wx.HORIZONTAL)
			btn = wx.Button(self, label=label, size=(300, 40))
			btn.Bind(wx.EVT_BUTTON, handler)
			txt = wx.StaticText(self, label=default, style=wx.ALIGN_LEFT | wx.ST_ELLIPSIZE_END)
			setattr(self, attr, txt)
			row.Add(btn, 0, wx.LEFT | wx.RIGHT | wx.EXPAND, 10)
			row.Add(txt, 0, wx.LEFT | wx.RIGHT | wx.EXPAND, 10)
			boxsizer.Add(0, 10, 0)
			boxsizer.Add(row, 0, wx.LEFT | wx.RIGHT | wx.EXPAND, 10)

		btn_start = wx.Button(self, label='Start to annotate images', size=(300, 40))
		btn_start.Bind(wx.EVT_BUTTON, self.start_annotation)
		boxsizer.Add(btn_start, 0, wx.RIGHT | wx.ALIGN_RIGHT | wx.TOP, 20)
		self.SetSizer(boxsizer)

	def select_images(self, event):
		wildcard = 'Image files(*.jpg;*.jpeg;*.png;*.tif;*.tiff)|*.jpg;*.jpeg;*.png;*.tif;*.tiff'
		dialog = wx.FileDialog(self, 'Select images(s)', '', '', wildcard, style=wx.FD_MULTIPLE)
		if dialog.ShowModal() == wx.ID_OK:
			self.path_to_images = sorted(dialog.GetPaths())
			self.text_input.SetLabel(f'Selected {len(self.path_to_images)} images in {os.path.dirname(self.path_to_images[0])}.')
		dialog.Destroy()

	def select_model(self, event):
		annotator_path = os.path.join(the_absolute_current_path, 'annotators')
		os.makedirs(annotator_path, exist_ok=True)
		annotators = sorted([
			i for i in os.listdir(annotator_path)
			if os.path.isdir(os.path.join(annotator_path, i)) and i not in ('__pycache__', '__init__')
		], key=lambda name: os.path.getmtime(os.path.join(annotator_path, name)), reverse=True)
		annotators.append('Choose a new directory of the Annotator')
		dlg = wx.SingleChoiceDialog(self, 'Select an Annotator', 'Select an Annotator', choices=annotators)
		if dlg.ShowModal() == wx.ID_OK:
			choice = dlg.GetStringSelection()
			if choice == 'Choose a new directory of the Annotator':
				d1 = wx.DirDialog(self, 'Select Annotator directory')
				self.path_to_annotator = d1.GetPath() if d1.ShowModal() == wx.ID_OK else None
				d1.Destroy()
			else:
				self.path_to_annotator = os.path.join(annotator_path, choice)
			if self.path_to_annotator:
				with open(os.path.join(self.path_to_annotator, 'model_parameters.txt')) as f:
					object_names = json.loads(f.read())['object_names']
				self.object_kinds = object_names
				for obj in self.object_kinds:
					dn = wx.NumberEntryDialog(self, f'Threshold for {obj} (0-100)', 'Value:', 'Threshold', 50, 0, 100)
					self.detection_threshold[obj] = (int(dn.GetValue()) / 100) if dn.ShowModal() == wx.ID_OK else 0.5
					dn.Destroy()
				self.text_model.SetLabel(f'Annotator: {os.path.basename(self.path_to_annotator)}  {self.detection_threshold}')
		dlg.Destroy()

	def specify_filters(self, event):
		choices = ['area', 'perimeter', 'roundness', 'height', 'width']
		dlg = wx.MultiChoiceDialog(self, 'Select filters', 'Filters', choices=choices)
		selected = [choices[i] for i in dlg.GetSelections()] if dlg.ShowModal() == wx.ID_OK else []
		dlg.Destroy()
		for ft in selected:
			vals = [0, np.inf]
			d1 = wx.NumberEntryDialog(self, f'Min {ft}:', 'Value:', f'Min {ft}', 0, 0, 10**12)
			if d1.ShowModal() == wx.ID_OK:
				vals[0] = int(d1.GetValue())
			d1.Destroy()
			d2 = wx.NumberEntryDialog(self, f'Max {ft} (0=inf):', 'Value:', f'Max {ft}', 0, 0, 10**12)
			if d2.ShowModal() == wx.ID_OK and int(d2.GetValue()) > 0:
				vals[1] = int(d2.GetValue())
			d2.Destroy()
			self.filters[ft] = vals
		self.text_filters.SetLabel(f'Filters: {self.filters}' if self.filters else 'Default: None')

	def start_annotation(self, event):
		if not self.path_to_images or not self.path_to_annotator:
			wx.MessageBox('Select images and a trained Annotator first.', 'Error', wx.OK | wx.ICON_ERROR)
			return
		aa = AutoAnnotation(self.path_to_images, self.path_to_annotator, self.object_kinds, detection_threshold=self.detection_threshold, filters=self.filters)
		aa.annotate_images(sliding=self.sliding, overlap=self.overlap_ratio)
