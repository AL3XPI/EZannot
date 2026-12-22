"""Active-learning flywheel engine: device-aware presets, staged training, auto-annotate, and LabGym validation."""

from __future__ import annotations

from collections import deque
import json
import os
import re
import shutil
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np
from PIL import Image

from .annotator import Annotator, TrainingCancelledError
from .project_state import (
	STATUS_ANNOTATED,
	STATUS_NO_SUBJECT,
	ProjectState,
	utc_now_iso,
)
from .tools import compute_area, compute_device, export_coco_dataset, normalize_open_polygon

FLYWHEEL_PRESETS: dict[str, dict] = {
	'bootstrap': {
		'label': 'Bootstrap (15-50 images)',
		'iters_cpu': 300,
		'iters_cpu_warm': 200,
		'iters_cuda': 600,
		'iters_cuda_warm': 400,
		'aug_methods': ['horizontal flipping', 'random brightening'],
	},
	'refinement': {
		'label': 'Refinement (50-200 images)',
		'iters_cpu': 600,
		'iters_cpu_warm': 350,
		'iters_cuda': 1200,
		'iters_cuda_warm': 600,
		'aug_methods': ['horizontal flipping', 'random brightening', 'random dimming'],
	},
	'final': {
		'label': 'Final (Detector-grade)',
		'iters_cpu': 1500,
		'iters_cpu_warm': 800,
		'iters_cuda': 3000,
		'iters_cuda_warm': 1500,
		'aug_methods': ['random rotation', 'horizontal flipping', 'random brightening', 'random dimming'],
	},
}


def get_preset_iterations(preset_key: str, device: Optional[str] = None, warm_start: bool = False) -> int:
	dev = device or compute_device(prefer_mps=False)
	preset = FLYWHEEL_PRESETS.get(preset_key, FLYWHEEL_PRESETS['bootstrap'])
	if dev == 'cuda':
		key = 'iters_cuda_warm' if warm_start else 'iters_cuda'
	else:
		key = 'iters_cpu_warm' if warm_start else 'iters_cpu'
	return int(preset[key])


def discover_project_models(project_dir: str, extra_dirs: Optional[list[str]] = None) -> list[dict]:
	"""Discover trained Annotator models under <project_dir>/models plus extra_dirs, newest on top."""
	candidates: list[str] = []
	models_root = os.path.join(project_dir, 'models') if project_dir else ''
	if models_root and os.path.isdir(models_root):
		for entry in os.listdir(models_root):
			full = os.path.join(models_root, entry)
			if os.path.isdir(full):
				candidates.append(full)
	for d in (extra_dirs or []):
		if d and os.path.isdir(d):
			candidates.append(d)

	seen_real: set[str] = set()
	found: list[dict] = []
	for folder in candidates:
		real = os.path.normcase(os.path.realpath(folder))
		if real in seen_real:
			continue
		params_p = os.path.join(folder, 'model_parameters.txt')
		weights_p = os.path.join(folder, 'model_final.pth')
		if not (os.path.isfile(params_p) and os.path.isfile(weights_p)):
			continue
		seen_real.add(real)
		try:
			with open(params_p, 'r') as f:
				params = json.loads(f.read())
		except Exception:
			params = {}
		name = os.path.basename(os.path.normpath(folder))
		m = re.search(r'round_(\d+)$', name)
		round_num = int(m.group(1)) if m else None
		try:
			mtime = float(os.path.getmtime(weights_p))
		except OSError:
			mtime = 0.0
		obj_names = list(params.get('object_names') or params.get('animal_names') or [])
		found.append({
			'name': name,
			'path': folder,
			'round_num': round_num,
			'mtime': mtime,
			'object_names': obj_names,
			'inferencing_framesize': int(params.get('inferencing_framesize', 640)),
		})

	found.sort(
		key=lambda item: (
			1 if item['round_num'] is not None else 0,
			item['round_num'] if item['round_num'] is not None else -1,
			item['mtime'],
		),
		reverse=True,
	)
	return found


def prepare_training_stage(
	project_state: ProjectState,
	information: dict,
	stage_dir: str,
	aug_methods: Optional[list[str]] = None,
	max_size: Optional[int] = None,
	progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> dict:
	"""Stage ONLY verified Annotated + No Subject images into stage_dir for flywheel training."""
	annotated_names = []
	no_subject_names = []
	for name, st in sorted(project_state.image_states.items()):
		img_path = os.path.join(project_state.image_dir, name)
		if not os.path.isfile(img_path):
			continue
		if st.status == STATUS_ANNOTATED and information.get(name, {}).get('polygons'):
			annotated_names.append(name)
		elif st.status == STATUS_NO_SUBJECT:
			no_subject_names.append(name)

	if not annotated_names:
		raise ValueError('Need at least 1 verified Annotated image with objects before training.')

	if os.path.isdir(stage_dir):
		shutil.rmtree(stage_dir)
	os.makedirs(stage_dir, exist_ok=True)

	include = annotated_names + no_subject_names
	summary = export_coco_dataset(
		project_state.image_dir,
		information,
		stage_dir,
		project_state.color_map,
		aug_methods=aug_methods or [],
		include_images=include,
		write_source_json=False,
		copy_images=True,
		progress_callback=progress_callback,
		max_size=max_size,
	)
	return {
		'stage_dir': stage_dir,
		'json_path': summary['json_path'],
		'annotated_count': len(annotated_names),
		'no_subject_count': len(no_subject_names),
		'images_written': summary['images_written'],
		'annotations_written': summary['annotations_written'],
	}


def validate_coco_for_labgym(dataset_dir: str, json_path: Optional[str] = None) -> dict:
	"""Validate a COCO instance-segmentation JSON folder for LabGym Detector training."""
	target_json = json_path or os.path.join(dataset_dir, 'annotations.json')
	errors: list[str] = []
	warnings: list[str] = []

	if not os.path.isfile(target_json):
		return {'valid': False, 'errors': [f'Missing annotation file: {target_json}'], 'warnings': [], 'stats': {}}

	try:
		with open(target_json, 'r') as f:
			coco = json.load(f)
	except Exception as exc:
		return {'valid': False, 'errors': [f'Invalid JSON: {exc}'], 'warnings': [], 'stats': {}}

	for key in ('categories', 'images', 'annotations'):
		if key not in coco or not isinstance(coco[key], list):
			errors.append(f'Missing or invalid "{key}" list.')
	if errors:
		return {'valid': False, 'errors': errors, 'warnings': warnings, 'stats': {}}

	valid_cats = [c for c in coco['categories'] if isinstance(c, dict) and c.get('id', 0) > 0 and c.get('name')]
	if not valid_cats:
		errors.append('No valid categories with id > 0 found.')
	cat_ids = {c['id'] for c in valid_cats}

	images = coco['images']
	if not images:
		errors.append('No images listed in annotations.json.')

	missing_files = []
	img_ids = set()
	for img in images:
		fname = img.get('file_name', '')
		img_ids.add(img.get('id'))
		if not fname or not os.path.isfile(os.path.join(dataset_dir, fname)):
			missing_files.append(fname or '<empty>')
	if missing_files:
		errors.append(f'{len(missing_files)} image file(s) missing from export folder (e.g. {missing_files[0]}).')

	bad_polys = 0
	orphan_anns = 0
	for ann in coco['annotations']:
		if ann.get('image_id') not in img_ids or ann.get('category_id') not in cat_ids:
			orphan_anns += 1
			continue
		segs = ann.get('segmentation')
		if not isinstance(segs, list) or not segs or not isinstance(segs[0], list) or len(segs[0]) < 6:
			bad_polys += 1
			continue
		raw = segs[0]
		pts = normalize_open_polygon([(raw[i], raw[i + 1]) for i in range(0, len(raw) - 1, 2)])
		if len(pts) < 3 or compute_area(pts) <= 0:
			bad_polys += 1

	if orphan_anns:
		warnings.append(f'{orphan_anns} annotation(s) reference missing image_id or category_id.')
	if bad_polys:
		errors.append(f'{bad_polys} annotation(s) have degenerate polygons (<3 points or zero area).')

	if not coco['annotations']:
		warnings.append('Dataset has 0 object annotations (only empty/No Subject images).')

	return {
		'valid': len(errors) == 0,
		'errors': errors,
		'warnings': warnings,
		'stats': {
			'categories': [c['name'] for c in valid_cats],
			'images': len(images),
			'annotations': len(coco['annotations']),
		},
	}


class TrainWorker:
	"""Background thread running staged flywheel Annotator training with live progress & cancel."""

	def __init__(
		self,
		project_state: ProjectState,
		information: dict,
		iterations: int,
		aug_methods: Optional[list[str]] = None,
		num_rois: int = 128,
		black_background: int = 1,
		inference_size: Optional[int] = None,
		init_weights: Optional[str] = None,
		on_progress: Optional[Callable[[dict], None]] = None,
		on_finished: Optional[Callable[[Optional[dict], Optional[Exception]], None]] = None,
	):
		self.project_state = project_state
		self.information = information
		self.iterations = int(iterations)
		self.aug_methods = list(aug_methods or [])
		self.num_rois = int(num_rois)
		self.black_background = int(black_background)
		self.inference_size = int(inference_size) if inference_size is not None else None
		self.init_weights = init_weights or ''
		self.on_progress = on_progress
		self.on_finished = on_finished
		self.stop_event = threading.Event()
		self._thread: Optional[threading.Thread] = None

	def start(self) -> None:
		self._thread = threading.Thread(target=self._run, daemon=True)
		self._thread.start()

	def cancel(self) -> None:
		self.stop_event.set()

	def _emit(self, payload: dict) -> None:
		if self.on_progress is not None:
			self.on_progress(payload)

	def _run(self) -> None:
		start_t = time.time()
		try:
			round_num = int(self.project_state.flywheel_round) + 1
			models_root = os.path.join(self.project_state.image_dir, 'models')
			out_dir = os.path.join(models_root, f'round_{round_num}')
			while os.path.exists(out_dir):
				round_num += 1
				out_dir = os.path.join(models_root, f'round_{round_num}')

			stage_dir = os.path.join(self.project_state.image_dir, '.ezannot_cache', f'train_stage_round_{round_num}')
			annotator = Annotator()

			# Determine inference size BEFORE staging so copies can be pre-resized once
			native_width = None
			for name, st in sorted(self.project_state.image_states.items()):
				if st.status in (STATUS_ANNOTATED, STATUS_NO_SUBJECT):
					p = os.path.join(self.project_state.image_dir, name)
					if os.path.isfile(p):
						im = cv2.imread(p)
						if im is not None:
							native_width = int(im.shape[1])
							break
			if native_width is None:
				raise ValueError('Need at least 1 readable verified image before training.')

			if self.inference_size is not None:
				inference_size = min(native_width, self.inference_size)
			else:
				inference_size = min(native_width, 1024 if annotator.device == 'cuda' else 640)

			def _stage_cb(done: int, tot: int, _fname: str):
				if done == 0 or done == tot or done % 10 == 0:
					self._emit({
						'phase': f'Staging {done}/{tot} frames (resized to {inference_size}px)...',
						'iter': 0,
						'max_iter': self.iterations,
						'loss': None,
						'elapsed': time.time() - start_t,
						'eta': None,
					})

			# Stage images ONCE (pre-resized), using fast in-memory Detectron2 augmentations instead of disk copies
			stage = prepare_training_stage(
				self.project_state,
				self.information,
				stage_dir,
				aug_methods=[],
				max_size=inference_size,
				progress_callback=_stage_cb,
			)
			if self.stop_event.is_set():
				raise TrainingCancelledError('Training cancelled by user.')

			iter_times: deque[tuple[int, float]] = deque(maxlen=25)

			def _cb(it: int, max_it: int, loss: Optional[float]):
				now = time.time()
				elapsed = now - start_t
				eta = None
				if it >= 1:
					iter_times.append((it, now))
					if it >= 3 and len(iter_times) >= 2:
						di = iter_times[-1][0] - iter_times[0][0]
						dt = iter_times[-1][1] - iter_times[0][1]
						if di > 0 and dt > 0:
							eta = (dt / di) * max(0, max_it - it)
				phase = (
					'Loading pretrained weights...'
					if it == 0
					else f'Training round {round_num} ({inference_size}px)...'
				)
				self._emit({
					'phase': phase,
					'iter': it,
					'max_iter': max_it,
					'loss': loss,
					'elapsed': elapsed,
					'eta': eta,
				})

			train_res = annotator.train(
				stage['json_path'],
				stage_dir,
				out_dir,
				self.iterations,
				inference_size,
				self.num_rois,
				black_background=self.black_background,
				progress_callback=_cb,
				stop_event=self.stop_event,
				aug_methods=self.aug_methods,
				init_weights=self.init_weights or None,
			)

			metrics = {
				'round': round_num,
				'output_dir': out_dir,
				'annotated_images': stage['annotated_count'],
				'no_subject_images': stage['no_subject_count'],
				'staged_images_with_aug': stage['images_written'],
				'in_memory_aug': self.aug_methods,
				'warm_start_from': self.init_weights or '',
				'iterations': self.iterations,
				'final_loss': train_res.get('final_loss'),
				'device': train_res.get('device'),
				'elapsed_seconds': round(time.time() - start_t, 2),
				'timestamp': utc_now_iso(),
			}
			with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:
				json.dump(metrics, f, indent=2)

			if self.on_finished is not None:
				self.on_finished(metrics, None)
		except Exception as exc:
			if self.on_finished is not None:
				self.on_finished(None, exc)


class AutoAnnotateWorker:
	"""Background thread running a trained Annotator and retaining per-polygon confidence scores."""

	def __init__(
		self,
		annotator_dir: str,
		image_paths: list[str],
		score_floor: float = 0.25,
		epsilon_ratio: float = 0.005,
		max_counts: Optional[dict[str, int]] = None,
		annotator_factory: Optional[Callable[[], Annotator]] = None,
		on_progress: Optional[Callable[[int, int, str], None]] = None,
		on_finished: Optional[Callable[[Optional[dict], Optional[Exception]], None]] = None,
	):
		self.annotator_dir = annotator_dir
		self.image_paths = list(image_paths)
		self.score_floor = float(score_floor)
		self.epsilon_ratio = float(epsilon_ratio)
		self.max_counts = dict(max_counts) if max_counts else {}
		self.annotator_factory = annotator_factory or Annotator
		self.on_progress = on_progress
		self.on_finished = on_finished
		self.stop_event = threading.Event()
		self._thread: Optional[threading.Thread] = None

	def start(self) -> None:
		self._thread = threading.Thread(target=self._run, daemon=True)
		self._thread.start()

	def cancel(self) -> None:
		self.stop_event.set()

	def run_sync(self) -> dict:
		"""Run synchronously (handy for unit tests)."""
		params_path = os.path.join(self.annotator_dir, 'model_parameters.txt')
		if not os.path.isfile(params_path):
			raise FileNotFoundError(f'Missing model_parameters.txt in {self.annotator_dir}')
		with open(params_path, 'r') as f:
			params = json.loads(f.read())
		object_kinds = list(params.get('object_names') or [])

		annotator = self.annotator_factory()
		annotator.load(self.annotator_dir, object_kinds)

		results: dict[str, dict] = {}
		total = len(self.image_paths)
		for idx, path in enumerate(self.image_paths, start=1):
			if self.stop_event.is_set():
				break
			name = os.path.basename(path)
			img = cv2.imread(path)
			if img is None:
				img = cv2.cvtColor(np.array(Image.open(path).convert('RGB')), cv2.COLOR_RGB2BGR)
			preds = annotator.predict_image_with_scores(
				img,
				object_kinds=object_kinds,
				detection_threshold=self.score_floor,
				epsilon_ratio=self.epsilon_ratio,
				max_counts=self.max_counts,
			)
			results[name] = {
				'polygons': [p['polygon'] for p in preds],
				'class_names': [p['class_name'] for p in preds],
				'confidences': [float(p['score']) for p in preds],
			}
			if self.on_progress is not None:
				self.on_progress(idx, total, name)
		return results

	def _run(self) -> None:
		try:
			res = self.run_sync()
			if self.on_finished is not None:
				self.on_finished(res, None)
		except Exception as exc:
			if self.on_finished is not None:
				self.on_finished(None, exc)
