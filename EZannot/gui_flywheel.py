"""Active-learning flywheel dialogs: Sample, Quick-Train, Auto-Annotate, and LabGym Export."""

from __future__ import annotations

import os
import threading
from typing import Optional

import wx

from .annotator import TrainingCancelledError, export_as_labgym_detector
from .flywheel import (
	FLYWHEEL_PRESETS,
	AutoAnnotateWorker,
	TrainWorker,
	discover_project_models,
	get_preset_iterations,
	validate_coco_for_labgym,
)
from .project_state import (
	STATUS_AI_SUGGESTED,
	STATUS_ANNOTATED,
	STATUS_NO_SUBJECT,
	STATUS_PENDING,
	STATUS_REVIEW,
	ProjectState,
)
from .tools import (
	compute_device,
	export_coco_dataset,
	image_sampler_directory_stats,
	sample_from_pool,
)

AUG_OPTIONS = [
	'random rotation',
	'horizontal flipping',
	'vertical flipping',
	'random brightening',
	'random dimming',
	'random blurring',
]


def compute_batch_options(total_pending: int) -> list[tuple[str, Optional[int]]]:
	"""Build fixed counts, percentage options, All Pending, and Custom for Auto-Annotate batching."""
	total = max(0, int(total_pending))
	opts: list[tuple[str, Optional[int]]] = []
	for fixed in (25, 50, 100):
		if fixed < total:
			opts.append((f'Next {fixed}', fixed))
	for pct in (10, 25, 50):
		n = max(1, int(round(total * (pct / 100.0))))
		if 0 < n < total:
			opts.append((f'{pct}% of Pending ({n})', n))
	opts.append((f'All Pending ({total})', None))
	opts.append(('Custom...', -1))
	return opts


def _fmt_time(seconds: Optional[float]) -> str:
	if seconds is None:
		return 'Calculating…'
	sec = max(0, int(round(seconds)))
	h, rem = divmod(sec, 3600)
	m, s = divmod(rem, 60)
	return f'{h}:{m:02d}:{s:02d}' if h > 0 else f'{m}:{s:02d}'


class SampleFromPoolDialog(wx.Dialog):
	"""Sample N unlabeled frames from a raw frame pool directly into the active project."""

	def __init__(self, parent, project_state: ProjectState):
		super().__init__(parent, title='Sample More Frames from Pool', size=(560, 320))
		self.project_state = project_state
		self.pool_dir = project_state.pool_dir or ''
		self.copied_count = 0
		self._build_ui()
		self._refresh_stats()
		self.CentreOnParent()

	def _build_ui(self):
		root = wx.BoxSizer(wx.VERTICAL)
		desc = wx.StaticText(
			self,
			label='Non-destructively copy new frames from your raw frame pool into this project without duplicates.',
		)
		desc.Wrap(520)
		root.Add(desc, 0, wx.ALL, 12)

		row_pool = wx.BoxSizer(wx.HORIZONTAL)
		btn_pool = wx.Button(self, label='Pool Folder…', size=(130, 32))
		btn_pool.Bind(wx.EVT_BUTTON, self._pick_pool)
		self.txt_pool = wx.TextCtrl(self, value=self.pool_dir)
		self.txt_pool.Bind(wx.EVT_TEXT, lambda e: (setattr(self, 'pool_dir', self.txt_pool.GetValue().strip()), self._refresh_stats()))
		row_pool.Add(btn_pool, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		row_pool.Add(self.txt_pool, 1, wx.ALIGN_CENTER_VERTICAL)
		root.Add(row_pool, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)

		self.lbl_stats = wx.StaticText(self, label='')
		root.Add(self.lbl_stats, 0, wx.LEFT | wx.RIGHT | wx.TOP, 12)

		opts = wx.BoxSizer(wx.HORIZONTAL)
		opts.Add(wx.StaticText(self, label='Frames to add:'), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		self.spin_n = wx.SpinCtrl(self, min=1, max=100000, initial=50, size=(90, -1))
		opts.Add(self.spin_n, 0, wx.RIGHT, 18)
		opts.Add(wx.StaticText(self, label='Seed:'), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		self.spin_seed = wx.SpinCtrl(self, min=0, max=999999, initial=42, size=(90, -1))
		opts.Add(self.spin_seed, 0)
		root.Add(opts, 0, wx.LEFT | wx.RIGHT | wx.TOP, 14)

		self.gauge = wx.Gauge(self, range=1, size=(-1, 16))
		root.Add(self.gauge, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 14)

		btns = wx.BoxSizer(wx.HORIZONTAL)
		btns.AddStretchSpacer(1)
		self.btn_run = wx.Button(self, label='Sample Frames', size=(150, 34))
		self.btn_run.Bind(wx.EVT_BUTTON, self._on_run)
		btns.Add(self.btn_run, 0, wx.RIGHT, 8)
		btns.Add(wx.Button(self, wx.ID_CANCEL, label='Close'), 0)
		root.Add(btns, 0, wx.EXPAND | wx.ALL, 12)
		self.SetSizer(root)

	def _pick_pool(self, event):
		dlg = wx.DirDialog(self, 'Select raw image pool folder', self.pool_dir or '')
		if dlg.ShowModal() == wx.ID_OK:
			self.pool_dir = dlg.GetPath()
			self.txt_pool.SetValue(self.pool_dir)
			self._refresh_stats()
		dlg.Destroy()

	def _refresh_stats(self):
		stats = image_sampler_directory_stats(self.pool_dir, self.project_state.image_dir)
		if self.pool_dir and os.path.isdir(self.pool_dir):
			self.lbl_stats.SetLabel(
				f'Pool: {stats["pool_count"]} images  •  Already in project: {stats["dataset_image_count"]}  •  Eligible: {stats["eligible_count"]}'
			)
		else:
			self.lbl_stats.SetLabel('Select a valid raw image pool folder.')

	def _on_run(self, event):
		if not self.pool_dir or not os.path.isdir(self.pool_dir):
			wx.MessageBox('Select a valid pool folder first.', 'Missing Pool', wx.OK | wx.ICON_WARNING)
			return
		self.project_state.pool_dir = self.pool_dir
		self.btn_run.Enable(False)
		n = int(self.spin_n.GetValue())
		seed = int(self.spin_seed.GetValue())

		def _worker():
			try:
				res = sample_from_pool(
					self.pool_dir,
					self.project_state.image_dir,
					n,
					seed=seed,
					progress_callback=lambda c, t, _: wx.CallAfter(lambda: (self.gauge.SetRange(max(1, t)), self.gauge.SetValue(c))),
				)
				wx.CallAfter(self._on_done, res, None)
			except Exception as exc:
				wx.CallAfter(self._on_done, None, exc)

		threading.Thread(target=_worker, daemon=True).start()

	def _on_done(self, res, err):
		self.btn_run.Enable(True)
		if err is not None:
			wx.MessageBox(str(err), 'Sample Error', wx.OK | wx.ICON_ERROR)
			return
		self.copied_count = int(res['copied'])
		msg = f'Added {res["copied"]} new frame(s) to Pending.'
		if res.get('warning'):
			msg += '\n' + res['warning']
		wx.MessageBox(msg, 'Sampling Complete', wx.OK | wx.ICON_INFORMATION)
		self.EndModal(wx.ID_OK)


class QuickTrainDialog(wx.Dialog):
	"""Non-blocking flywheel Quick-Train dialog with device-aware presets, loss readout, and Cancel."""

	def __init__(self, parent, project_state: ProjectState, information: dict, image_paths: list[str]):
		super().__init__(parent, title='Train Annotator', size=(560, 480))
		self.project_state = project_state
		self.information = information
		self.image_paths = image_paths
		self.device = compute_device(prefer_mps=False)
		self.worker: Optional[TrainWorker] = None
		self.trained_metrics: Optional[dict] = None
		self.launch_auto_annotate: bool = False
		self.discovered_models = discover_project_models(
			project_state.image_dir,
			extra_dirs=[project_state.active_annotator_dir] if project_state.active_annotator_dir else None,
		)
		self.latest_model = self.discovered_models[0] if self.discovered_models else None

		self._build_ui()
		self.Bind(wx.EVT_CLOSE, self._on_close)
		self.CentreOnParent()

	def _build_ui(self):
		root = wx.BoxSizer(wx.VERTICAL)
		names = [os.path.basename(p) for p in self.image_paths]
		counts = self.project_state.status_counts(names)

		summary_box = wx.StaticBox(self, label='Training Data')
		sb = wx.StaticBoxSizer(summary_box, wx.VERTICAL)
		sum_grid = wx.FlexGridSizer(cols=2, hgap=24, vgap=4)
		sum_grid.Add(wx.StaticText(self, label=f'Annotated: {counts[STATUS_ANNOTATED]}'), 0)
		sum_grid.Add(wx.StaticText(self, label=f'No Subject (empty): {counts[STATUS_NO_SUBJECT]}'), 0)
		sum_grid.Add(wx.StaticText(self, label=f'Output: models/round_{self.project_state.flywheel_round + 1}'), 0)
		sum_grid.Add(wx.StaticText(self, label=f'Excluded: {counts[STATUS_AI_SUGGESTED]} AI, {counts[STATUS_PENDING]} pending'), 0)
		sb.Add(sum_grid, 0, wx.ALL, 8)
		root.Add(sb, 0, wx.EXPAND | wx.ALL, 12)

		grid = wx.FlexGridSizer(cols=2, hgap=12, vgap=10)
		grid.AddGrowableCol(1, 1)

		grid.Add(wx.StaticText(self, label='Preset:'), 0, wx.ALIGN_CENTER_VERTICAL)
		self._preset_keys = ['bootstrap', 'refinement', 'final']
		default_preset_idx = 1 if (counts[STATUS_ANNOTATED] >= 50 and self.latest_model is not None) else 0
		self.choice_preset = wx.Choice(self, choices=[FLYWHEEL_PRESETS[k]['label'] for k in self._preset_keys] + ['Custom'])
		self.choice_preset.SetSelection(default_preset_idx)
		self.choice_preset.Bind(wx.EVT_CHOICE, self._on_preset_changed)
		grid.Add(self.choice_preset, 1, wx.EXPAND)

		use_warm_default = self.latest_model is not None
		init_iters = get_preset_iterations(self._preset_keys[default_preset_idx], self.device, warm_start=use_warm_default)
		grid.Add(wx.StaticText(self, label='Iterations:'), 0, wx.ALIGN_CENTER_VERTICAL)
		self.spin_iters = wx.SpinCtrl(
			self,
			min=20,
			max=100000,
			initial=init_iters,
			size=(110, -1),
		)
		grid.Add(self.spin_iters, 0)

		grid.Add(wx.StaticText(self, label='Training Size:'), 0, wx.ALIGN_CENTER_VERTICAL)
		self._size_values = [640, 800, 1024, None]
		self.choice_size = wx.Choice(self, choices=[
			'640 px (fast)',
			'800 px (balanced)',
			'1024 px (high)',
			'Native width',
		])
		self.choice_size.SetSelection(2 if self.device == 'cuda' else 0)
		grid.Add(self.choice_size, 1, wx.EXPAND)

		bg_lbl = wx.StaticText(self, label='Background:')
		wx.Window.SetToolTip(bg_lbl, 'Saved as model metadata for LabGym.')
		grid.Add(bg_lbl, 0, wx.ALIGN_CENTER_VERTICAL)
		self.choice_bg = wx.Choice(self, choices=['Lighter than subject', 'Darker / black'])
		self.choice_bg.SetSelection(0)
		grid.Add(self.choice_bg, 1, wx.EXPAND)

		root.Add(grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)

		self.chk_light_aug = wx.CheckBox(self, label='Use in-memory augmentation (flip + brightness/contrast)')
		self.chk_light_aug.SetValue(True)
		root.Add(self.chk_light_aug, 0, wx.LEFT | wx.RIGHT | wx.TOP, 12)

		self.chk_warm_start: Optional[wx.CheckBox] = None
		if self.latest_model is not None:
			proj_classes = sorted(self.project_state.class_names)
			model_classes = sorted(self.latest_model.get('object_names') or [])
			suffix = 'faster convergence' if proj_classes == model_classes else 'backbone only, classes changed'
			self.chk_warm_start = wx.CheckBox(self, label=f'Warm-start from {self.latest_model["name"]} ({suffix})')
			self.chk_warm_start.SetValue(True)
			self.chk_warm_start.Bind(wx.EVT_CHECKBOX, self._on_preset_changed)
			root.Add(self.chk_warm_start, 0, wx.LEFT | wx.RIGHT | wx.TOP, 8)

		# Progress area
		self.lbl_phase = wx.StaticText(self, label='Ready.')
		root.Add(self.lbl_phase, 0, wx.LEFT | wx.RIGHT | wx.TOP, 14)

		self.gauge = wx.Gauge(self, range=100, size=(-1, 18))
		root.Add(self.gauge, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

		self.lbl_metrics = wx.StaticText(self, label='Iter: -   |   Loss: -   |   Elapsed: 0:00   |   ETA: -')
		root.Add(self.lbl_metrics, 0, wx.LEFT | wx.RIGHT | wx.TOP, 6)

		btns = wx.BoxSizer(wx.HORIZONTAL)
		btns.AddStretchSpacer(1)
		self.btn_start = wx.Button(self, label='Start Training', size=(140, 34))
		self.btn_start.Bind(wx.EVT_BUTTON, self._on_start)
		self.btn_cancel = wx.Button(self, label='Cancel', size=(90, 34))
		self.btn_cancel.Bind(wx.EVT_BUTTON, self._on_cancel)
		btns.Add(self.btn_start, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		btns.Add(self.btn_cancel, 0, wx.ALIGN_CENTER_VERTICAL)
		root.Add(btns, 0, wx.EXPAND | wx.ALL, 14)

		self.SetSizer(root)

	def _on_preset_changed(self, event):
		sel = self.choice_preset.GetSelection()
		if 0 <= sel < len(self._preset_keys):
			warm = bool(self.chk_warm_start and self.chk_warm_start.GetValue())
			self.spin_iters.SetValue(get_preset_iterations(self._preset_keys[sel], self.device, warm_start=warm))

	def _on_start(self, event):
		if self.worker is not None:
			return
		sel = self.choice_preset.GetSelection()
		aug = []
		if self.chk_light_aug.GetValue() and 0 <= sel < len(self._preset_keys):
			aug = list(FLYWHEEL_PRESETS[self._preset_keys[sel]]['aug_methods'])
		elif self.chk_light_aug.GetValue():
			aug = list(FLYWHEEL_PRESETS['refinement']['aug_methods'])
		black_bg = 0 if self.choice_bg.GetSelection() == 1 else 1
		iters = int(self.spin_iters.GetValue())
		inf_size = self._size_values[self.choice_size.GetSelection()]
		init_weights = None
		if self.chk_warm_start is not None and self.chk_warm_start.GetValue() and self.latest_model is not None:
			init_weights = os.path.join(self.latest_model['path'], 'model_final.pth')

		self.btn_start.Enable(False)
		self.choice_preset.Enable(False)
		self.spin_iters.Enable(False)
		self.choice_size.Enable(False)
		self.chk_light_aug.Enable(False)
		if self.chk_warm_start is not None:
			self.chk_warm_start.Enable(False)
		self.gauge.SetRange(max(1, iters))
		self.gauge.SetValue(0)

		self.worker = TrainWorker(
			self.project_state,
			self.information,
			iterations=iters,
			aug_methods=aug,
			black_background=black_bg,
			inference_size=inf_size,
			init_weights=init_weights,
			on_progress=lambda p: wx.CallAfter(self._on_progress, p),
			on_finished=lambda m, e: wx.CallAfter(self._on_finished, m, e),
		)
		self.worker.start()

	def _on_progress(self, p: dict):
		if not self:
			return
		self.lbl_phase.SetLabel(str(p.get('phase', 'Training…')))
		it = int(p.get('iter', 0))
		mx = max(1, int(p.get('max_iter', 1)))
		self.gauge.SetRange(mx)
		self.gauge.SetValue(min(it, mx))
		loss = p.get('loss')
		loss_s = f'{loss:.4f}' if isinstance(loss, (int, float)) else '-'
		self.lbl_metrics.SetLabel(
			f'Iteration: {it}/{mx}   •   Loss: {loss_s}   •   Elapsed: {_fmt_time(p.get("elapsed"))}   •   ETA: {_fmt_time(p.get("eta"))}'
		)

	def _on_finished(self, metrics: Optional[dict], err: Optional[Exception]):
		self.worker = None
		self.btn_start.Enable(True)
		self.choice_preset.Enable(True)
		self.spin_iters.Enable(True)
		self.choice_size.Enable(True)
		self.chk_light_aug.Enable(True)
		if self.chk_warm_start is not None:
			self.chk_warm_start.Enable(True)

		if isinstance(err, TrainingCancelledError):
			self.lbl_phase.SetLabel('Training cancelled.')
			return
		if err is not None:
			wx.MessageBox(f'Training failed:\n{err}', 'Training Error', wx.OK | wx.ICON_ERROR)
			self.lbl_phase.SetLabel('Training failed.')
			return

		self.trained_metrics = metrics
		self.project_state.active_annotator_dir = metrics['output_dir']
		self.project_state.flywheel_round = int(metrics['round'])
		self.lbl_phase.SetLabel(f'Round {metrics["round"]} complete!')
		dlg = wx.MessageDialog(
			self,
			f'Round {metrics["round"]} model saved!\n'
			f'Trained on {metrics["annotated_images"]} annotated + {metrics["no_subject_images"]} empty images.\n\n'
			'Auto-Annotate Pending images now?',
			'Training Complete',
			wx.YES_NO | wx.ICON_INFORMATION,
		)
		self.launch_auto_annotate = dlg.ShowModal() == wx.ID_YES
		dlg.Destroy()
		self.EndModal(wx.ID_OK)

	def _on_cancel(self, event):
		if self.worker is not None:
			self.lbl_phase.SetLabel('Cancelling after current step…')
			self.worker.cancel()
		else:
			self.EndModal(wx.ID_CANCEL)

	def _on_close(self, event):
		if self.worker is not None:
			self.worker.cancel()
			event.Veto()
			return
		event.Skip()


class AutoAnnotateDialog(wx.Dialog):
	"""Batch auto-annotate Pending frames and move them into AI-Suggested with confidence scores."""

	def __init__(self, parent, project_state: ProjectState, pending_paths: list[str]):
		super().__init__(parent, title='Auto-Annotate Pending Images', size=(580, 420))
		self.project_state = project_state
		self.pending_paths = list(pending_paths)
		self.discovered_models = discover_project_models(
			project_state.image_dir,
			extra_dirs=[project_state.active_annotator_dir] if project_state.active_annotator_dir else None,
		)
		self.annotator_dir = (
			self.discovered_models[0]['path']
			if self.discovered_models
			else (project_state.active_annotator_dir or '')
		)
		self.results: Optional[dict] = None
		self.selected_sort_mode = 'low_conf'
		self.worker: Optional[AutoAnnotateWorker] = None

		self._build_ui()
		self.CentreOnParent()

	def _build_ui(self):
		root = wx.BoxSizer(wx.VERTICAL)
		root.Add(
			wx.StaticText(self, label=f'Pending images available: {len(self.pending_paths)}'),
			0,
			wx.ALL,
			12,
		)

		row_model_pick = wx.BoxSizer(wx.HORIZONTAL)
		row_model_pick.Add(wx.StaticText(self, label='Model (newest first):'), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		model_labels = [
			f'{m["name"]} (newest)' if i == 0 else m['name']
			for i, m in enumerate(self.discovered_models)
		] + ['Browse folder...']
		self.choice_model = wx.Choice(self, choices=model_labels)
		self.choice_model.SetSelection(0 if self.discovered_models else len(model_labels) - 1)
		self.choice_model.Bind(wx.EVT_CHOICE, self._on_model_choice)
		row_model_pick.Add(self.choice_model, 1, wx.ALIGN_CENTER_VERTICAL)
		root.Add(row_model_pick, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)

		row_model = wx.BoxSizer(wx.HORIZONTAL)
		btn_model = wx.Button(self, label='Browse...', size=(100, 30))
		btn_model.Bind(wx.EVT_BUTTON, self._pick_model)
		self.txt_model = wx.TextCtrl(self, value=self.annotator_dir)
		self.txt_model.Bind(wx.EVT_TEXT, lambda e: setattr(self, 'annotator_dir', self.txt_model.GetValue().strip()))
		row_model.Add(btn_model, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		row_model.Add(self.txt_model, 1, wx.ALIGN_CENTER_VERTICAL)
		root.Add(row_model, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)

		grid = wx.FlexGridSizer(cols=2, hgap=12, vgap=10)
		grid.AddGrowableCol(1, 1)

		grid.Add(wx.StaticText(self, label='Batch size:'), 0, wx.ALIGN_CENTER_VERTICAL)
		self._batch_options = compute_batch_options(len(self.pending_paths))
		batch_row = wx.BoxSizer(wx.HORIZONTAL)
		self.choice_batch = wx.Choice(self, choices=[lbl for lbl, _ in self._batch_options])
		self.choice_batch.SetSelection(0)
		self.choice_batch.Bind(wx.EVT_CHOICE, self._on_batch_choice)
		max_p = max(1, len(self.pending_paths))
		self.spin_custom = wx.SpinCtrl(self, min=1, max=max_p, initial=min(25, max_p), size=(86, -1))
		self.spin_custom.Enable(self._batch_options[0][1] == -1)
		batch_row.Add(self.choice_batch, 1, wx.EXPAND | wx.RIGHT, 8)
		batch_row.Add(self.spin_custom, 0, wx.ALIGN_CENTER_VERTICAL)
		grid.Add(batch_row, 1, wx.EXPAND)

		grid.Add(wx.StaticText(self, label='Min confidence floor (%):'), 0, wx.ALIGN_CENTER_VERTICAL)
		self.spin_floor = wx.SpinCtrl(self, min=5, max=95, initial=25, size=(80, -1))
		grid.Add(self.spin_floor, 0)

		grid.Add(wx.StaticText(self, label='After run, open AI-Suggested sorted by:'), 0, wx.ALIGN_CENTER_VERTICAL)
		self._sort_keys = ['low_conf', 'high_conf']
		self.choice_sort = wx.Choice(self, choices=['Lowest Confidence First (active learning)', 'Highest Confidence First (fast approve)'])
		self.choice_sort.SetSelection(0)
		grid.Add(self.choice_sort, 1, wx.EXPAND)
		root.Add(grid, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 12)

		caps = self.project_state.class_max_counts()
		cap_txt = (
			'Class count caps: ' + ', '.join(f'{k} <= {v}' for k, v in caps.items())
			if caps
			else 'Class count caps: none (edit class limits in sidebar)'
		)
		root.Add(wx.StaticText(self, label=cap_txt), 0, wx.LEFT | wx.RIGHT | wx.TOP, 10)

		self.lbl_prog = wx.StaticText(self, label='Ready.')
		root.Add(self.lbl_prog, 0, wx.LEFT | wx.RIGHT | wx.TOP, 12)
		self.gauge = wx.Gauge(self, range=1, size=(-1, 18))
		root.Add(self.gauge, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 6)

		btns = wx.BoxSizer(wx.HORIZONTAL)
		btns.AddStretchSpacer(1)
		self.btn_run = wx.Button(self, label='Run Auto-Annotate', size=(160, 36))
		self.btn_run.Bind(wx.EVT_BUTTON, self._on_run)
		self.btn_cancel = wx.Button(self, label='Cancel', size=(100, 36))
		self.btn_cancel.Bind(wx.EVT_BUTTON, self._on_cancel)
		btns.Add(self.btn_run, 0, wx.RIGHT, 8)
		btns.Add(self.btn_cancel, 0)
		root.Add(btns, 0, wx.EXPAND | wx.ALL, 12)
		self.SetSizer(root)

	def _on_model_choice(self, event):
		sel = self.choice_model.GetSelection()
		if 0 <= sel < len(self.discovered_models):
			self.annotator_dir = self.discovered_models[sel]['path']
			self.txt_model.SetValue(self.annotator_dir)
		else:
			self._pick_model(None)

	def _on_batch_choice(self, event):
		sel = self.choice_batch.GetSelection()
		if 0 <= sel < len(self._batch_options):
			val = self._batch_options[sel][1]
			self.spin_custom.Enable(val == -1)
			if isinstance(val, int) and val > 0:
				self.spin_custom.SetValue(min(val, max(1, len(self.pending_paths))))
			elif val is None:
				self.spin_custom.SetValue(max(1, len(self.pending_paths)))

	def _pick_model(self, event):
		dlg = wx.DirDialog(self, 'Select trained Annotator folder', self.annotator_dir or self.project_state.image_dir)
		if dlg.ShowModal() == wx.ID_OK:
			self.annotator_dir = dlg.GetPath()
			self.txt_model.SetValue(self.annotator_dir)
		dlg.Destroy()

	def _on_run(self, event):
		if self.worker is not None:
			return
		if not self.pending_paths:
			wx.MessageBox('No Pending images to annotate.', 'Info', wx.OK | wx.ICON_INFORMATION)
			return
		if not self.annotator_dir or not os.path.isfile(os.path.join(self.annotator_dir, 'model_parameters.txt')):
			wx.MessageBox('Select a valid Annotator folder containing model_parameters.txt.', 'Missing Model', wx.OK | wx.ICON_WARNING)
			return

		self.project_state.active_annotator_dir = self.annotator_dir
		sel_batch = self._batch_options[self.choice_batch.GetSelection()][1]
		if sel_batch == -1:
			batch_limit = int(self.spin_custom.GetValue())
		else:
			batch_limit = sel_batch
		targets = self.pending_paths[:batch_limit] if batch_limit is not None else self.pending_paths
		floor = self.spin_floor.GetValue() / 100.0
		self.selected_sort_mode = self._sort_keys[self.choice_sort.GetSelection()]

		self.btn_run.Enable(False)
		self.gauge.SetRange(max(1, len(targets)))
		self.gauge.SetValue(0)
		self.lbl_prog.SetLabel('Loading Annotator model…')

		self.worker = AutoAnnotateWorker(
			self.annotator_dir,
			targets,
			score_floor=floor,
			max_counts=self.project_state.class_max_counts(),
			on_progress=lambda d, t, n: wx.CallAfter(self._on_progress, d, t, n),
			on_finished=lambda r, e: wx.CallAfter(self._on_finished, r, e),
		)
		self.worker.start()

	def _on_progress(self, done: int, total: int, name: str):
		self.gauge.SetRange(max(1, total))
		self.gauge.SetValue(done)
		self.lbl_prog.SetLabel(f'Annotated {done} / {total}: {name}')

	def _on_finished(self, res: Optional[dict], err: Optional[Exception]):
		self.worker = None
		self.btn_run.Enable(True)
		if err is not None:
			wx.MessageBox(f'Auto-Annotate failed:\n{err}', 'Error', wx.OK | wx.ICON_ERROR)
			return
		self.results = res or {}
		self.EndModal(wx.ID_OK)

	def _on_cancel(self, event):
		if self.worker is not None:
			self.worker.cancel()
		else:
			self.EndModal(wx.ID_CANCEL)


class LabGymExportDialog(wx.Dialog):
	"""Validated 1-click export of verified COCO dataset (and optional LabGym Detector weights)."""

	def __init__(self, parent, project_state: ProjectState, information: dict, image_paths: list[str]):
		super().__init__(parent, title='Export for LabGym Detector', size=(600, 490))
		self.project_state = project_state
		self.information = information
		self.image_paths = image_paths
		self.export_dir = project_state.export_dir or (project_state.image_dir + '_export')
		self._build_ui()
		self.CentreOnParent()

	def _build_ui(self):
		root = wx.BoxSizer(wx.VERTICAL)
		names = [os.path.basename(p) for p in self.image_paths]
		counts = self.project_state.status_counts(names)
		self._verified_names = [
			os.path.basename(p) for p in self.image_paths
			if self.project_state.ensure_image_state(os.path.basename(p)).status in (STATUS_ANNOTATED, STATUS_NO_SUBJECT)
		]

		summary_box = wx.StaticBox(self, label='Export Scope (verified frames only)')
		sb = wx.StaticBoxSizer(summary_box, wx.VERTICAL)
		sb.Add(
			wx.StaticText(
				self,
				label=(
					f'✓ Included:  {counts[STATUS_ANNOTATED]} Annotated  +  {counts[STATUS_NO_SUBJECT]} No Subject  =  {len(self._verified_names)} frames\n'
					f'✗ Excluded:  {counts[STATUS_AI_SUGGESTED]} unverified AI-Suggested  •  {counts[STATUS_REVIEW]} in Review  •  {counts[STATUS_PENDING]} Pending'
				),
			),
			0,
			wx.ALL,
			8,
		)
		root.Add(sb, 0, wx.EXPAND | wx.ALL, 12)

		row_out = wx.BoxSizer(wx.HORIZONTAL)
		btn_out = wx.Button(self, label='Export Folder…', size=(140, 32))
		btn_out.Bind(wx.EVT_BUTTON, self._pick_out)
		self.txt_out = wx.TextCtrl(self, value=self.export_dir)
		self.txt_out.Bind(wx.EVT_TEXT, lambda e: setattr(self, 'export_dir', self.txt_out.GetValue().strip()))
		row_out.Add(btn_out, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		row_out.Add(self.txt_out, 1, wx.ALIGN_CENTER_VERTICAL)
		root.Add(row_out, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 12)

		self.chk_export_only = wx.CheckBox(self, label='Write annotations.json in Export Folder only (keep raw folder clean)')
		self.chk_export_only.SetValue(bool(self.project_state.export_only_to_export_folder))
		root.Add(self.chk_export_only, 0, wx.LEFT | wx.RIGHT | wx.TOP, 10)

		aug_box = wx.StaticBox(self, label='Optional Augmentation (applies to exported copies only)')
		ab = wx.StaticBoxSizer(aug_box, wx.VERTICAL)
		grid = wx.GridSizer(2, 3, 4, 8)
		self._aug_checks: dict[str, wx.CheckBox] = {}
		existing_aug = set(self.project_state.aug_methods or [])
		for opt in AUG_OPTIONS:
			chk = wx.CheckBox(self, label=opt)
			chk.SetValue(opt in existing_aug)
			grid.Add(chk, 0)
			self._aug_checks[opt] = chk
		ab.Add(grid, 0, wx.ALL, 8)
		root.Add(ab, 0, wx.EXPAND | wx.ALL, 12)

		self.lbl_status = wx.StaticText(self, label='Ready to export and validate for LabGym.')
		root.Add(self.lbl_status, 0, wx.LEFT | wx.RIGHT, 12)

		det_row = wx.BoxSizer(wx.HORIZONTAL)
		self.btn_export_det = wx.Button(self, label='Export Active Annotator as LabGym Detector…', size=(310, 32))
		self.btn_export_det.Bind(wx.EVT_BUTTON, self._on_export_detector)
		self.btn_export_det.Enable(bool(self.project_state.active_annotator_dir and os.path.isdir(self.project_state.active_annotator_dir)))
		det_row.Add(self.btn_export_det, 0)
		root.Add(det_row, 0, wx.LEFT | wx.RIGHT | wx.TOP, 12)

		btns = wx.BoxSizer(wx.HORIZONTAL)
		btns.AddStretchSpacer(1)
		self.btn_export = wx.Button(self, label='Export && Validate Dataset', size=(210, 36))
		self.btn_export.Bind(wx.EVT_BUTTON, self._on_export_dataset)
		btn_close = wx.Button(self, wx.ID_CANCEL, label='Close', size=(90, 36))
		btns.Add(self.btn_export, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
		btns.Add(btn_close, 0, wx.ALIGN_CENTER_VERTICAL)
		root.Add(btns, 0, wx.EXPAND | wx.ALL, 12)
		self.SetSizer(root)

	def _pick_out(self, event):
		dlg = wx.DirDialog(self, 'Select export folder', self.export_dir)
		if dlg.ShowModal() == wx.ID_OK:
			self.export_dir = dlg.GetPath()
			self.txt_out.SetValue(self.export_dir)
		dlg.Destroy()

	def _on_export_dataset(self, event):
		if not self._verified_names:
			wx.MessageBox('No verified Annotated or No Subject images to export yet.', 'Nothing to Export', wx.OK | wx.ICON_INFORMATION)
			return
		out_dir = self.export_dir.strip()
		if not out_dir:
			wx.MessageBox('Please choose an export folder.', 'Missing Folder', wx.OK | wx.ICON_WARNING)
			return

		aug = [k for k, chk in self._aug_checks.items() if chk.GetValue()]
		self.project_state.export_dir = out_dir
		self.project_state.aug_methods = aug
		self.project_state.export_only_to_export_folder = self.chk_export_only.GetValue()

		self.lbl_status.SetLabel('Exporting dataset…')
		wx.YieldIfNeeded()
		summary = export_coco_dataset(
			self.project_state.image_dir,
			self.information,
			out_dir,
			self.project_state.color_map,
			aug_methods=aug,
			include_images=self._verified_names,
			write_source_json=not self.project_state.export_only_to_export_folder,
		)
		val = validate_coco_for_labgym(out_dir, summary['json_path'])
		if val['valid']:
			msg = (
				f'✓ Validated LabGym COCO dataset!\n\n'
				f'Images exported: {summary["images_written"]} ({summary["empty_images"]} No Subject)\n'
				f'Annotations: {summary["annotations_written"]}\n'
				f'Classes: {", ".join(val["stats"]["categories"])}\n'
				f'Folder: {out_dir}'
			)
			if val['warnings']:
				msg += '\n\nNotes:\n- ' + '\n- '.join(val['warnings'][:5])
			self.lbl_status.SetLabel('✓ Export valid and ready for LabGym.')
			wx.MessageBox(msg, 'Export Complete', wx.OK | wx.ICON_INFORMATION)
		else:
			self.lbl_status.SetLabel('Export completed with validation errors.')
			wx.MessageBox('Validation errors:\n- ' + '\n- '.join(val['errors']), 'Validation Failed', wx.OK | wx.ICON_ERROR)

	def _on_export_detector(self, event):
		ann_dir = self.project_state.active_annotator_dir
		if not ann_dir or not os.path.isdir(ann_dir):
			wx.MessageBox('No active trained Annotator model yet.', 'Missing Model', wx.OK | wx.ICON_WARNING)
			return
		dlg = wx.DirDialog(self, 'Choose destination folder for LabGym Detector')
		if dlg.ShowModal() != wx.ID_OK:
			dlg.Destroy()
			return
		out_dir = dlg.GetPath()
		dlg.Destroy()
		try:
			res = export_as_labgym_detector(ann_dir, out_dir)
			wx.MessageBox(
				f'Exported LabGym Detector!\n\n'
				f'Classes (animal_names): {", ".join(res["animal_names"])}\n'
				f'Frame size: {res["inferencing_framesize"]}\n'
				f'Folder: {res["output_dir"]}\n\n'
				'Copy this folder into LabGym’s Detectors/ directory.',
				'LabGym Detector Exported',
				wx.OK | wx.ICON_INFORMATION,
			)
		except Exception as exc:
			wx.MessageBox(f'Failed to export Detector:\n{exc}', 'Export Error', wx.OK | wx.ICON_ERROR)
