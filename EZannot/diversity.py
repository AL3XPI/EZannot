"""Fast visual diversity ordering and natural filename sorting for LabGym frame pools."""

from __future__ import annotations

import json
import os
import re
from typing import Callable, Optional

import cv2
import numpy as np


def natural_sort_key(filename: str):
	"""Sort key that orders numeric segments numerically (punch01_11 < punch01_110 < punch01_1001)."""
	parts = re.split(r'(\d+)', os.path.basename(filename).lower())
	return [int(p) if p.isdigit() else p for p in parts]


def extract_visual_descriptor(image_path: str) -> Optional[np.ndarray]:
	"""Compute a compact L2-normalized HSV spatial + edge descriptor for an image."""
	img = cv2.imread(image_path)
	if img is None:
		return None
	small = cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA)
	hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
	gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

	# 2x2 spatial grid HSV histograms so background/camera/lighting/pose shifts all register
	feats = []
	h2, w2 = small.shape[0] // 2, small.shape[1] // 2
	for r0, r1 in ((0, h2), (h2, small.shape[0])):
		for c0, c1 in ((0, w2), (w2, small.shape[1])):
			patch = hsv[r0:r1, c0:c1]
			hh = cv2.calcHist([patch], [0], None, [8], [0, 180]).flatten()
			hs = cv2.calcHist([patch], [1], None, [4], [0, 256]).flatten()
			hv = cv2.calcHist([patch], [2], None, [4], [0, 256]).flatten()
			feats.extend((hh, hs, hv))

	# Global luminance/edge stats
	gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
	gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
	mag = np.sqrt(gx * gx + gy * gy)
	feats.append(np.array([
		float(np.mean(gray)),
		float(np.std(gray)),
		float(np.mean(mag)),
		float(np.std(mag)),
	], dtype=np.float32))

	vec = np.concatenate([f.astype(np.float32) for f in feats])
	norm = float(np.linalg.norm(vec))
	if norm > 1e-8:
		vec /= norm
	return vec


def compute_diverse_order(
	image_paths: list[str],
	cache_dir: Optional[str] = None,
	progress_callback: Optional[Callable[[int, int], None]] = None,
) -> list[str]:
	"""Order image_paths so the most visually diverse/representative frames appear first.

	Uses greedy farthest-point sampling (MaxMin cosine distance) over cached lightweight
	spatial HSV + edge descriptors. Starts from the dataset medoid.
	"""
	if len(image_paths) <= 2:
		return sorted(image_paths, key=natural_sort_key)

	cache_path = os.path.join(cache_dir, 'diversity_descriptors.json') if cache_dir else None
	cache: dict[str, dict] = {}
	if cache_path and os.path.isfile(cache_path):
		try:
			with open(cache_path, 'r') as f:
				raw = json.load(f)
			if isinstance(raw, dict):
				cache = raw
		except Exception:
			cache = {}

	valid_paths: list[str] = []
	descriptors: list[np.ndarray] = []
	cache_dirty = False
	total = len(image_paths)

	for idx, path in enumerate(image_paths, start=1):
		name = os.path.basename(path)
		try:
			st = os.stat(path)
			sig = [int(st.st_size), int(st.st_mtime)]
		except OSError:
			sig = [0, 0]

		cached = cache.get(name)
		vec = None
		if isinstance(cached, dict) and cached.get('sig') == sig and isinstance(cached.get('vec'), list):
			vec = np.asarray(cached['vec'], dtype=np.float32)
		else:
			vec = extract_visual_descriptor(path)
			if vec is not None:
				cache[name] = {'sig': sig, 'vec': [round(float(x), 4) for x in vec]}
				cache_dirty = True

		if vec is not None and vec.size > 0:
			valid_paths.append(path)
			descriptors.append(vec)
		if progress_callback is not None and (idx == total or idx % 25 == 0):
			progress_callback(idx, total)

	if cache_dirty and cache_path:
		try:
			os.makedirs(cache_dir, exist_ok=True)
			tmp = cache_path + '.tmp'
			with open(tmp, 'w') as f:
				json.dump(cache, f)
			os.replace(tmp, cache_path)
		except OSError:
			pass

	if len(valid_paths) <= 2:
		return sorted(image_paths, key=natural_sort_key)

	mat = np.vstack(descriptors)
	# Ensure rows are unit-normalized
	norms = np.linalg.norm(mat, axis=1, keepdims=True)
	norms[norms < 1e-8] = 1.0
	mat = mat / norms

	n = mat.shape[0]
	mean_vec = np.mean(mat, axis=0)
	mn = float(np.linalg.norm(mean_vec))
	if mn > 1e-8:
		mean_vec /= mn
	# Start at medoid (most representative frame)
	first_idx = int(np.argmax(mat @ mean_vec))

	selected_order = [first_idx]
	selected_mask = np.zeros(n, dtype=bool)
	selected_mask[first_idx] = True

	# Track minimum cosine distance to already-selected set for each image
	sims = mat @ mat[first_idx]
	min_dist = 1.0 - sims
	min_dist[first_idx] = -1.0

	for _ in range(1, n):
		next_idx = int(np.argmax(min_dist))
		if selected_mask[next_idx]:
			break
		selected_order.append(next_idx)
		selected_mask[next_idx] = True
		new_dist = 1.0 - (mat @ mat[next_idx])
		min_dist = np.minimum(min_dist, new_dist)
		min_dist[selected_mask] = -1.0

	ordered = [valid_paths[i] for i in selected_order]
	seen = set(ordered)
	for p in sorted(image_paths, key=natural_sort_key):
		if p not in seen:
			ordered.append(p)
	return ordered
