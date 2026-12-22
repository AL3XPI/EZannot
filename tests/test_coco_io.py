import json
import os
import cv2
import numpy as np

from EZannot.tools import (
	read_annotation,
	mask_to_polygon,
	point_in_polygon,
	normalize_open_polygon,
	export_coco_dataset,
)


def _write_img(path, w=200, h=150):
	img = np.full((h, w, 3), 220, dtype=np.uint8)
	cv2.imwrite(str(path), img)


def test_read_annotation_non_contiguous_ids_and_reordered_categories(tmp_path):
	coco = {
		'info': {},
		'licenses': [],
		'categories': [
			{'id': 10, 'name': 'monkey', 'supercategory': 'none'},
			{'id': 42, 'name': 'toy', 'supercategory': 'none'},
		],
		'images': [
			{'id': 100, 'file_name': 'frame_b.jpg', 'width': 200, 'height': 150},
			{'id': 7, 'file_name': 'frame_a.jpg', 'width': 200, 'height': 150},
			{'id': 999, 'file_name': 'frame_empty.jpg', 'width': 200, 'height': 150},
		],
		'annotations': [
			{
				'id': 501,
				'image_id': 7,
				'category_id': 42,
				'segmentation': [[10, 10, 50, 10, 50, 50, 10, 50, 10, 10]],
				'area': 1600,
				'bbox': [10, 10, 40, 40],
				'iscrowd': 0,
			},
			{
				'id': 502,
				'image_id': 100,
				'category_id': 10,
				'segmentation': [[20, 20, 80, 20, 80, 70, 20, 70]],
				'area': 3000,
				'bbox': [20, 20, 60, 50],
				'iscrowd': 0,
			},
		],
	}
	(tmp_path / 'annotations.json').write_text(json.dumps(coco))

	info = read_annotation(str(tmp_path))
	assert info['frame_a.jpg']['class_names'] == ['toy']
	assert len(info['frame_a.jpg']['polygons'][0]) == 4  # closing duplicate stripped
	assert info['frame_b.jpg']['class_names'] == ['monkey']
	assert info['frame_empty.jpg']['polygons'] == []


def test_read_annotation_ignores_orphans_and_malformed_polygons(tmp_path):
	coco = {
		'categories': [{'id': 1, 'name': 'mouse'}],
		'images': [{'id': 1, 'file_name': 'img1.jpg', 'width': 100, 'height': 100}],
		'annotations': [
			{'id': 1, 'image_id': 999, 'category_id': 1, 'segmentation': [[0, 0, 10, 0, 10, 10]]},
			{'id': 2, 'image_id': 1, 'category_id': 1, 'segmentation': [[0, 0, 5, 5]]},
			{'id': 3, 'image_id': 1, 'category_id': 1, 'segmentation': []},
		],
	}
	(tmp_path / 'annotations.json').write_text(json.dumps(coco))
	info = read_annotation(str(tmp_path))
	assert info['img1.jpg']['polygons'] == []


def test_point_in_polygon_and_normalize():
	poly = [(10, 10), (100, 10), (100, 100), (10, 100), (10, 10)]
	norm = normalize_open_polygon(poly)
	assert len(norm) == 4
	assert point_in_polygon(50, 50, norm) is True
	assert point_in_polygon(150, 50, norm) is False
	assert point_in_polygon(10, 10, norm) is True


def test_mask_to_polygon_returns_clean_tuples():
	mask = np.zeros((100, 100), dtype=np.uint8)
	cv2.rectangle(mask, (20, 20), (80, 70), 1, -1)
	poly = mask_to_polygon(mask)
	assert len(poly) >= 4
	assert all(isinstance(p, tuple) and len(p) == 2 for p in poly)


def test_export_coco_dataset_filters_to_verified_images_and_backs_up(tmp_path):
	img_dir = tmp_path / 'src'
	out_dir = tmp_path / 'out'
	img_dir.mkdir()
	out_dir.mkdir()
	for name in ('labeled.jpg', 'empty.jpg', 'pending.jpg', 'ai_unverified.jpg'):
		_write_img(img_dir / name)

	(out_dir / 'annotations.json').write_text(json.dumps({'old': True}))

	information = {
		'labeled.jpg': {
			'polygons': [[(10, 10), (80, 10), (80, 80), (10, 80)]],
			'class_names': ['monkey'],
		},
		'empty.jpg': {'polygons': [], 'class_names': []},
		'ai_unverified.jpg': {
			'polygons': [[(5, 5), (20, 5), (20, 20)]],
			'class_names': ['monkey'],
		},
	}

	summary = export_coco_dataset(
		str(img_dir),
		information,
		str(out_dir),
		{'monkey': (0, 220, 80)},
		aug_methods=[],
		include_images=['labeled.jpg', 'empty.jpg'],
		write_source_json=False,
	)

	assert summary['images_written'] == 2
	assert summary['annotations_written'] == 1
	assert summary['empty_images'] == 1
	assert (out_dir / 'annotations.json.bak').is_file()
	assert os.path.isfile(out_dir / 'labeled.jpg')
	assert os.path.isfile(out_dir / 'empty.jpg')
	assert not os.path.exists(out_dir / 'ai_unverified.jpg')
	assert not os.path.exists(img_dir / 'annotations.json')

	exported = json.loads((out_dir / 'annotations.json').read_text())
	assert [i['file_name'] for i in exported['images']] == ['empty.jpg', 'labeled.jpg']
	# Round-trip through read_annotation
	loaded = read_annotation(str(out_dir))
	assert loaded['labeled.jpg']['class_names'] == ['monkey']
	assert loaded['empty.jpg']['polygons'] == []


def test_export_coco_dataset_with_augmentation(tmp_path):
	img_dir = tmp_path / 'src'
	out_dir = tmp_path / 'out'
	img_dir.mkdir()
	_write_img(img_dir / 'a.jpg')
	information = {
		'a.jpg': {'polygons': [[(20, 20), (80, 20), (80, 80), (20, 80)]], 'class_names': ['subject']},
	}
	summary = export_coco_dataset(
		str(img_dir),
		information,
		str(out_dir),
		{'subject': (255, 0, 0)},
		aug_methods=['horizontal flipping'],
		include_images=['a.jpg'],
	)
	assert summary['images_written'] == 2
	assert summary['annotations_written'] == 2


def test_export_coco_dataset_max_size_resizes_and_scales_polygons(tmp_path):
	img_dir = tmp_path / 'src'
	out_dir = tmp_path / 'out'
	img_dir.mkdir()
	_write_img(img_dir / 'big.jpg', w=200, h=100)
	information = {
		'big.jpg': {'polygons': [[(20, 10), (120, 10), (120, 90), (20, 90)]], 'class_names': ['punch']},
	}
	summary = export_coco_dataset(
		str(img_dir),
		information,
		str(out_dir),
		{'punch': (46, 204, 113)},
		aug_methods=[],
		include_images=['big.jpg'],
		max_size=100,
	)
	assert summary['images_written'] == 1
	resized = cv2.imread(str(out_dir / 'big.jpg'))
	assert resized.shape[1] == 100 and resized.shape[0] == 50
	coco = json.loads((out_dir / 'annotations.json').read_text())
	assert coco['images'][0]['width'] == 100 and coco['images'][0]['height'] == 50
	seg = coco['annotations'][0]['segmentation'][0]
	assert seg == [10, 5, 60, 5, 60, 45, 10, 45]
	assert coco['annotations'][0]['bbox'] == [10, 5, 50, 40]
	assert coco['annotations'][0]['area'] == 2000.0
