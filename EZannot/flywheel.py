"""Active-learning flywheel engine: device-aware presets, staged training, auto-annotate, and LabGym validation."""

from __future__ import annotations

import json
import os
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
		'iters_cuda': 600,
		'aug_methods': ['horizontal flipping', 'random brightening'],
	},
	'refinement': {
		'label': 'Refinement (50-200 images)',
		'iters_cpu': 800,
		'iters_cuda': 1500,
		'aug_methods': ['horizontal flipping', 'random brightening', 'random dimming'],
	},
	'final': {
		'label': 'Final (Detector-grade)',
		'iters_cpu': 2000,
		'iters_cuda': 4000,
		'aug_methods': ['random rotation', 'horizontal flipping', 'random brightening', 'random dimming'],
	},
}


def get_preset_iterations(preset_key: str, device: Optional[str] = None) -> int:
	dev = device or compute_device(prefer_mps=False)
	preset = FLYWHEEL_PRESETS.get(preset_key, FLYWHEEL_PRESETS['bootstrap'])
	return int(preset['iters_cuda'] if dev == 'cuda' else preset['iters_cpu'])


def prepare_training_stage(
	project_state: ProjectState,
	information: dict,
	stage_dir: str,
	aug_methods: Optional[list[str]] = None,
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
			self._emit({'phase': 'Preparing training stage…', 'iter': 0, 'max_iter': self.iterations, 'loss': None, 'elapsed': 0.0, 'eta': None})

			stage = prepare_training_stage(self.project_state, self.information, stage_dir, aug_methods=self.aug_methods)
			if self.stop_event.is_set():
				raise TrainingCancelledError('Training cancelled by user.')

			# Determine inference size from first staged image
			sample_img = None
			for name in sorted(os.listdir(stage_dir)):
				if os.path.splitext(name)[1].lower() in ('.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'):
					sample_img = cv2.imread(os.path.join(stage_dir, name))
					if sample_img is not None:
						break
			if sample_img is None:
				raise RuntimeError('Failed to read staged training image.')
			native_width = int(sample_img.shape[1])
			annotator = Annotator()
			if self.inference_size is not None:
				inference_size = min(native_width, self.inference_size)
			else:
				inference_size = min(native_width, 1024 if annotator.device == 'cuda' else 640)

			def _cb(it: int, max_it: int, loss: Optional[float]):
				elapsed = time.time() - start_t
				eta = ((elapsed / max(1, it)) * max(0, max_it - it)) if it >= 2 else None
				phase = (
					'Downloading/loading pretrained weights…'
					if it == 0
					else f'Training round {round_num} ({annotator.device.upper()}, {inference_size}px)…'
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
			)

			metrics = {
				'round': round_num,
				'output_dir': out_dir,
				'annotated_images': stage['annotated_count'],
				'no_subject_images': stage['no_subject_count'],
				'staged_images_with_aug': stage['images_written'],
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
