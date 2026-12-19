import json
import cv2
import numpy as np

from EZannot.tools import image_sampler_directory_stats, sample_from_pool


def _write_img(path):
	cv2.imwrite(str(path), np.zeros((32, 32, 3), dtype=np.uint8))


def test_sampler_deduplicates_disk_and_json_and_is_reproducible(tmp_path):
	pool = tmp_path / 'pool'
	ds1 = tmp_path / 'ds1'
	ds2 = tmp_path / 'ds2'
	for d in (pool, ds1, ds2):
		d.mkdir()
	for i in range(10):
		_write_img(pool / f'frame_{i:02d}.jpg')

	# Already on disk
	_write_img(ds1 / 'frame_00.jpg')
	# Already in annotations.json only
	(ds1 / 'annotations.json').write_text(json.dumps({
		'images': [{'id': 0, 'file_name': 'FRAME_01.jpg'}],
		'annotations': [],
		'categories': [],
	}))

	stats = image_sampler_directory_stats(str(pool), str(ds1))
	assert stats == {'pool_count': 10, 'dataset_image_count': 2, 'eligible_count': 8}

	res1 = sample_from_pool(str(pool), str(ds1), n_samples=3, seed=123)
	assert res1['copied'] == 3
	assert res1['warning'] is None
	assert 'frame_00.jpg' not in res1['copied_names']
	assert 'frame_01.jpg' not in res1['copied_names']

	# Reproducible with same seed on matching dataset state
	_write_img(ds2 / 'frame_00.jpg')
	(ds2 / 'annotations.json').write_text(json.dumps({
		'images': [{'id': 0, 'file_name': 'FRAME_01.jpg'}],
		'annotations': [],
		'categories': [],
	}))
	res2 = sample_from_pool(str(pool), str(ds2), n_samples=3, seed=123)
	assert res2['copied_names'] == res1['copied_names']

	# Warning when asking for more than remaining eligible
	res3 = sample_from_pool(str(pool), str(ds1), n_samples=50, seed=1)
	assert res3['copied'] == 5
	assert res3['warning'] is not None
