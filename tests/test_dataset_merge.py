import json
import cv2
import numpy as np

from EZannot.dataset_merge import (
	COLLISION_KEEP_A,
	COLLISION_KEEP_B,
	COLLISION_REVIEW,
	MergeOptions,
	merge_datasets,
	preview_merge,
)


def _write_img(path, val=100):
	cv2.imwrite(str(path), np.full((50, 50, 3), val, dtype=np.uint8))


def _write_coco(folder, cats, images, anns):
	coco = {'info': {}, 'licenses': [], 'categories': cats, 'images': images, 'annotations': anns}
	(folder / 'annotations.json').write_text(json.dumps(coco))


def test_merge_datasets_disjoint_and_category_union(tmp_path):
	dir_a = tmp_path / 'a'
	dir_b = tmp_path / 'b'
	dir_out = tmp_path / 'out'
	for d in (dir_a, dir_b, dir_out):
		d.mkdir()
	_write_img(dir_a / 'img1.jpg')
	_write_img(dir_b / 'img2.jpg')
	_write_coco(
		dir_a,
		[{'id': 1, 'name': 'monkey'}],
		[{'id': 0, 'file_name': 'img1.jpg', 'width': 50, 'height': 50}],
		[{'id': 0, 'image_id': 0, 'category_id': 1, 'segmentation': [[5, 5, 25, 5, 25, 25]], 'area': 200, 'bbox': [5, 5, 20, 20], 'iscrowd': 0}],
	)
	_write_coco(
		dir_b,
		[{'id': 1, 'name': 'toy'}],
		[{'id': 0, 'file_name': 'img2.jpg', 'width': 50, 'height': 50}],
		[{'id': 0, 'image_id': 0, 'category_id': 1, 'segmentation': [[1, 1, 10, 1, 10, 10]], 'area': 40, 'bbox': [1, 1, 9, 9], 'iscrowd': 0}],
	)

	prev = preview_merge(str(dir_a), str(dir_b))
	assert prev.unique_image_count == 2
	assert prev.both == []

	res = merge_datasets(str(dir_a), str(dir_b), str(dir_out), MergeOptions(collision_policy=COLLISION_KEEP_A))
	assert res.images_copied == 2
	assert res.annotations_written == 2
	merged = json.loads((dir_out / 'annotations.json').read_text())
	assert {c['name'] for c in merged['categories']} == {'monkey', 'toy'}


def test_merge_datasets_collision_policies(tmp_path):
	dir_a = tmp_path / 'a'
	dir_b = tmp_path / 'b'
	dir_out = tmp_path / 'out'
	for d in (dir_a, dir_b, dir_out):
		d.mkdir()
	_write_img(dir_a / 'same.jpg', val=10)
	_write_img(dir_b / 'same.jpg', val=200)
	_write_coco(
		dir_a,
		[{'id': 1, 'name': 'monkey'}],
		[{'id': 0, 'file_name': 'same.jpg', 'width': 50, 'height': 50}],
		[{'id': 0, 'image_id': 0, 'category_id': 1, 'segmentation': [[1, 1, 10, 1, 10, 10]], 'area': 40, 'bbox': [1, 1, 9, 9], 'iscrowd': 0}],
	)
	_write_coco(
		dir_b,
		[{'id': 1, 'name': 'monkey'}],
		[{'id': 0, 'file_name': 'same.jpg', 'width': 50, 'height': 50}],
		[
			{'id': 0, 'image_id': 0, 'category_id': 1, 'segmentation': [[1, 1, 10, 1, 10, 10]], 'area': 40, 'bbox': [1, 1, 9, 9], 'iscrowd': 0},
			{'id': 1, 'image_id': 0, 'category_id': 1, 'segmentation': [[20, 20, 30, 20, 30, 30]], 'area': 50, 'bbox': [20, 20, 10, 10], 'iscrowd': 0},
		],
	)

	res_b = merge_datasets(str(dir_a), str(dir_b), str(dir_out), MergeOptions(collision_policy=COLLISION_KEEP_B))
	assert res_b.annotations_written == 2

	res_r = merge_datasets(
		str(dir_a),
		str(dir_b),
		str(dir_out),
		MergeOptions(collision_policy=COLLISION_REVIEW, collision_choices={'same.jpg': 'a'}),
	)
	assert res_r.annotations_written == 1
	assert res_r.backed_up_json is True
