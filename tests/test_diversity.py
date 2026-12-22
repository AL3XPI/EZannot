import os

import cv2
import numpy as np

from EZannot.diversity import compute_diverse_order, natural_sort_key


def test_natural_sort_key_orders_numeric_suffixes():
	names = ['punch01_1001.jpg', 'punch01_2.jpg', 'punch01_110.jpg', 'punch01_11.jpg', 'punch02_1.jpg']
	ordered = sorted(names, key=natural_sort_key)
	assert ordered == [
		'punch01_2.jpg',
		'punch01_11.jpg',
		'punch01_110.jpg',
		'punch01_1001.jpg',
		'punch02_1.jpg',
	]


def test_compute_diverse_order_spreads_clusters_and_caches(tmp_path):
	# 6 images in 3 visually distinct clusters (red, green, blue), grouped together by filename
	specs = [
		('img_1.jpg', (0, 0, 220)),
		('img_2.jpg', (0, 0, 215)),
		('img_3.jpg', (0, 220, 0)),
		('img_4.jpg', (0, 215, 0)),
		('img_5.jpg', (220, 0, 0)),
		('img_6.jpg', (215, 0, 0)),
	]
	paths = []
	for name, bgr in specs:
		p = tmp_path / name
		canvas = np.full((64, 64, 3), bgr, dtype=np.uint8)
		# Give one quadrant a white box so edge/spatial stats vary cleanly
		cv2.rectangle(canvas, (4, 4), (24, 24), (255, 255, 255), -1)
		cv2.imwrite(str(p), canvas)
		paths.append(str(p))

	cache_dir = tmp_path / 'cache'
	ordered = compute_diverse_order(paths, cache_dir=str(cache_dir))
	assert len(ordered) == 6
	assert set(ordered) == set(paths)

	# First 3 frames should hit all 3 distinct color clusters (not img_1, img_2 together)
	cluster_map = {
		'img_1.jpg': 'r', 'img_2.jpg': 'r',
		'img_3.jpg': 'g', 'img_4.jpg': 'g',
		'img_5.jpg': 'b', 'img_6.jpg': 'b',
	}
	top3_clusters = {cluster_map[os.path.basename(p)] for p in ordered[:3]}
	assert top3_clusters == {'r', 'g', 'b'}

	# Descriptor cache file written and reused deterministically
	cache_file = cache_dir / 'diversity_descriptors.json'
	assert cache_file.is_file()
	ordered_cached = compute_diverse_order(paths, cache_dir=str(cache_dir))
	assert ordered_cached == ordered
