"""Load-once SAM2 service with LRU embedding cache, async prefetch, and box/point prompts."""

from __future__ import annotations

import gc
import os
import threading
from collections import OrderedDict
from typing import Optional

import numpy as np
from PIL import Image

from .project_state import is_git_lfs_pointer, is_valid_sam2_checkpoint
from .tools import compute_device, mask_to_polygon


class SAM2Service:
	"""Manages a single SAM2ImagePredictor with embedding caching and safe MPS->CPU fallback."""

	def __init__(self, max_cache: int = 5):
		self.max_cache = max(1, int(max_cache))
		self._lock = threading.Lock()
		self._predictor = None
		self._model_cfg: Optional[str] = None
		self._model_cp: Optional[str] = None
		self._device: str = 'cpu'
		self._cache: OrderedDict[tuple[str, float], dict] = OrderedDict()
		self._current_key: Optional[tuple[str, float]] = None
		self._prefetch_target: Optional[str] = None
		self._prefetch_thread: Optional[threading.Thread] = None
		self.last_error: Optional[str] = None

	@property
	def is_loaded(self) -> bool:
		return self._predictor is not None

	@property
	def device(self) -> str:
		return self._device

	@property
	def model_name(self) -> str:
		if self._model_cp:
			return os.path.splitext(os.path.basename(self._model_cp))[0]
		return 'SAM2'

	def _cache_key(self, image_path: str) -> tuple[str, float]:
		real = os.path.realpath(image_path)
		try:
			mtime = os.path.getmtime(real)
		except OSError:
			mtime = 0.0
		return (real, mtime)

	def _clear_device_cache(self) -> None:
		try:
			import torch
			if torch.cuda.is_available():
				torch.cuda.empty_cache()
			if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
				if hasattr(torch, 'mps') and hasattr(torch.mps, 'empty_cache'):
					torch.mps.empty_cache()
		except Exception:
			pass

	def load(self, model_cfg: str, model_cp: str, prefer_mps: bool = True) -> bool:
		"""Load SAM2 model once. Falls back cleanly from MPS to CPU if needed."""
		with self._lock:
			if (
				self._predictor is not None
				and self._model_cfg == model_cfg
				and self._model_cp == model_cp
			):
				return True

			if is_git_lfs_pointer(model_cp):
				self.last_error = (
					f'"{os.path.basename(model_cp)}" is a Git LFS pointer stub '
					'(not downloaded weights). Select a folder with real SAM2 .pt weights.'
				)
				return False
			if not is_valid_sam2_checkpoint(model_cp):
				self.last_error = (
					f'"{os.path.basename(model_cp)}" is missing or not a valid SAM2 checkpoint.'
				)
				return False

			self.last_error = None
			self._cache.clear()
			self._current_key = None
			target_device = compute_device(prefer_mps=prefer_mps)
			candidates = [target_device] + (['cpu'] if target_device != 'cpu' else [])

			from EZannot.sam2.build_sam import build_sam2
			from EZannot.sam2.sam2_image_predictor import SAM2ImagePredictor

			last_exc = None
			for dev in candidates:
				try:
					model = build_sam2(model_cfg, model_cp, device=dev)
					self._predictor = SAM2ImagePredictor(model)
					self._model_cfg = model_cfg
					self._model_cp = model_cp
					self._device = dev
					return True
				except Exception as exc:
					last_exc = exc
					self._predictor = None
			self.last_error = str(last_exc) if last_exc else 'Unknown SAM2 load error'
			return False

	def unload(self) -> None:
		with self._lock:
			self._prefetch_target = None
			self._predictor = None
			self._model_cfg = None
			self._model_cp = None
			self._cache.clear()
			self._current_key = None
		gc.collect()
		self._clear_device_cache()

	def _apply_cached(self, key: tuple[str, float]) -> bool:
		entry = self._cache.get(key)
		if entry is None or self._predictor is None:
			return False
		self._cache.move_to_end(key)
		self._predictor._features = entry['features']
		self._predictor._orig_hw = entry['orig_hw']
		self._predictor._is_image_set = True
		self._current_key = key
		return True

	def _store_cache(self, key: tuple[str, float]) -> None:
		if self._predictor is None or not getattr(self._predictor, '_is_image_set', False):
			return
		self._cache[key] = {
			'features': self._predictor._features,
			'orig_hw': self._predictor._orig_hw,
		}
		self._cache.move_to_end(key)
		while len(self._cache) > self.max_cache:
			self._cache.popitem(last=False)

	def _ensure_image_locked(self, image_path: str, rgb_array: Optional[np.ndarray] = None) -> bool:
		if self._predictor is None:
			return False
		key = self._cache_key(image_path)
		if self._current_key == key and getattr(self._predictor, '_is_image_set', False):
			return True
		if self._apply_cached(key):
			return True
		if rgb_array is None:
			rgb_array = np.array(Image.open(image_path).convert('RGB'))
		try:
			self._predictor.set_image(rgb_array)
		except (RuntimeError, NotImplementedError) as exc:
			# Safe MPS -> CPU fallback on first unsupported op
			if self._device == 'mps' and self._model_cfg and self._model_cp:
				self._device = 'cpu'
				from EZannot.sam2.build_sam import build_sam2
				from EZannot.sam2.sam2_image_predictor import SAM2ImagePredictor
				self._predictor = SAM2ImagePredictor(build_sam2(self._model_cfg, self._model_cp, device='cpu'))
				self._cache.clear()
				self._predictor.set_image(rgb_array)
			else:
				self.last_error = str(exc)
				return False
		self._store_cache(key)
		self._current_key = key
		return True

	def set_image(self, image_path: str, rgb_array: Optional[np.ndarray] = None) -> bool:
		with self._lock:
			return self._ensure_image_locked(image_path, rgb_array=rgb_array)

	def prefetch_async(self, image_path: Optional[str]) -> None:
		"""Encode the next image on a background thread so stepping forward feels instant."""
		if not image_path or not self.is_loaded or not os.path.isfile(image_path):
			return
		key = self._cache_key(image_path)
		if key in self._cache:
			return
		self._prefetch_target = image_path

		def _worker(target_path: str) -> None:
			if self._prefetch_target != target_path:
				return
			try:
				rgb = np.array(Image.open(target_path).convert('RGB'))
			except Exception:
				return
			if self._prefetch_target != target_path:
				return
			with self._lock:
				if self._predictor is None or self._prefetch_target != target_path:
					return
				prev_key = self._current_key
				if self._cache_key(target_path) in self._cache:
					return
				ok = self._ensure_image_locked(target_path, rgb_array=rgb)
				# Restore previously active image embedding so user clicks stay on current image
				if ok and prev_key is not None and prev_key in self._cache:
					self._apply_cached(prev_key)

		t = threading.Thread(target=_worker, args=(image_path,), daemon=True)
		self._prefetch_thread = t
		t.start()

	def predict_points(
		self,
		image_path: str,
		fg_points: list[tuple[int, int]],
		bg_points: Optional[list[tuple[int, int]]] = None,
		box_xyxy: Optional[tuple[int, int, int, int]] = None,
		epsilon_ratio: float = 0.005,
	) -> tuple[list[tuple[int, int]], Optional[np.ndarray], float]:
		bg_points = bg_points or []
		if not fg_points and not bg_points and box_xyxy is None:
			return [], None, 0.0
		with self._lock:
			if not self._ensure_image_locked(image_path):
				return [], None, 0.0
			kwargs: dict = {'multimask_output': box_xyxy is None}
			if fg_points or bg_points:
				pts = list(fg_points) + list(bg_points)
				labels = [1] * len(fg_points) + [0] * len(bg_points)
				kwargs['point_coords'] = np.asarray(pts, dtype=np.float32)
				kwargs['point_labels'] = np.asarray(labels, dtype=np.int32)
			if box_xyxy is not None:
				x1, y1, x2, y2 = box_xyxy
				kwargs['box'] = np.asarray([min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)], dtype=np.float32)
			masks, scores, _ = self._predictor.predict(**kwargs)
			best_idx = int(np.argmax(scores))
			mask = masks[best_idx]
			score = float(scores[best_idx])
			polygon = mask_to_polygon(mask, epsilon_ratio=epsilon_ratio)
			return polygon, mask, score

	def predict_box(
		self,
		image_path: str,
		box_xyxy: tuple[int, int, int, int],
		fg_points: Optional[list[tuple[int, int]]] = None,
		bg_points: Optional[list[tuple[int, int]]] = None,
		epsilon_ratio: float = 0.005,
	) -> tuple[list[tuple[int, int]], Optional[np.ndarray], float]:
		return self.predict_points(
			image_path,
			fg_points=fg_points or [],
			bg_points=bg_points or [],
			box_xyxy=box_xyxy,
			epsilon_ratio=epsilon_ratio,
		)
