import os
import shutil
import numpy as np
import pytest

from EZannot.editor_canvas import (
	hit_test_edge,
	hit_test_polygon,
	hit_test_vertex,
	zoom_around_point,
)
from EZannot.editor_history import (
	HistoryAction,
	UndoRedoStack,
	apply_image_payload,
	snapshot_image_payload,
)
from EZannot.gui_annotating import (
	SORT_FILENAME,
	SORT_HIGH_CONF,
	SORT_LOW_CONF,
	SORT_RECENT,
	filter_predictions_by_threshold,
	matches_class_count_filter,
	sort_queue_paths,
)
from EZannot.editor_sidebar import clamp_count_range
from EZannot.project_state import ImageState, STATUS_AI_SUGGESTED, STATUS_ANNOTATED
from EZannot.sam2_service import SAM2Service


def test_undo_redo_stack_and_cap():
	info = {'a.jpg': {'polygons': [], 'class_names': []}}
	stack = UndoRedoStack(maxlen=3)

	for i in range(4):
		before = snapshot_image_payload(info, 'a.jpg')
		info['a.jpg']['polygons'].append([(0, 0), (10 + i, 0), (10 + i, 10)])
		info['a.jpg']['class_names'].append('punch')
		after = snapshot_image_payload(info, 'a.jpg')
		stack.push(HistoryAction('commit', f'Add {i}', {'a.jpg': before}, {'a.jpg': after}))

	assert stack.undo_count == 3  # capped at maxlen=3

	act = stack.undo()
	assert act is not None and act.label == 'Add 3'
	apply_image_payload(info, 'a.jpg', act.images_before['a.jpg'])
	assert len(info['a.jpg']['polygons']) == 3

	redone = stack.redo()
	assert redone is not None and redone.label == 'Add 3'
	apply_image_payload(info, 'a.jpg', redone.images_after['a.jpg'])
	assert len(info['a.jpg']['polygons']) == 4

	# New push clears redo branch
	stack.undo()
	assert stack.can_redo
	stack.push(HistoryAction('other', 'Branch', {}, {}))
	assert not stack.can_redo


def test_hit_testing_prefers_smallest_overlapping_polygon():
	big = [(0, 0), (200, 0), (200, 200), (0, 200)]
	small = [(50, 50), (100, 50), (100, 100), (50, 100)]
	assert hit_test_polygon([big, small], 75, 75) == 1
	assert hit_test_polygon([big, small], 20, 20) == 0
	assert hit_test_polygon([big, small], 250, 250) is None


def test_hit_test_vertex_and_edge():
	poly = [(10, 10), (110, 10), (110, 110), (10, 110)]
	assert hit_test_vertex([poly], 112, 12, radius_img=6.0) == (0, 1)
	assert hit_test_vertex([poly], 60, 60, radius_img=6.0) is None

	edge = hit_test_edge([poly], 60, 13, dist_img=5.0)
	assert edge is not None
	assert edge[0] == 0 and edge[1] == 0
	assert abs(edge[2][0] - 60) <= 1 and abs(edge[2][1] - 10) <= 1


def test_zoom_around_point_keeps_cursor_anchor_fixed():
	old_scale, new_scale = 1.0, 2.0
	ox, oy = 50.0, 40.0
	cx, cy = 250.0, 140.0
	old_ix = (cx - ox) / old_scale
	old_iy = (cy - oy) / old_scale
	nox, noy = zoom_around_point(old_scale, new_scale, ox, oy, cx, cy)
	new_ix = (cx - nox) / new_scale
	new_iy = (cy - noy) / new_scale
	assert abs(old_ix - new_ix) < 1e-6
	assert abs(old_iy - new_iy) < 1e-6


def test_queue_sorting_and_filtering():
	states = {
		'a.jpg': ImageState(status=STATUS_AI_SUGGESTED, confidences=[0.95]),
		'b.jpg': ImageState(status=STATUS_AI_SUGGESTED, confidences=[0.30, 0.80]),
		'c.jpg': ImageState(status=STATUS_AI_SUGGESTED, confidences=[0.60]),
		'd.jpg': ImageState(status=STATUS_AI_SUGGESTED, confidences=[]),
	}
	paths = ['/x/a.jpg', '/x/b.jpg', '/x/c.jpg', '/x/d.jpg']
	low = [os.path.basename(p) for p in sort_queue_paths(paths, states, SORT_LOW_CONF)]
	high = [os.path.basename(p) for p in sort_queue_paths(paths, states, SORT_HIGH_CONF)]
	assert low == ['b.jpg', 'c.jpg', 'a.jpg', 'd.jpg']
	assert high == ['a.jpg', 'c.jpg', 'b.jpg', 'd.jpg']

	assert matches_class_count_filter(['monkey', 'monkey', 'toy'], {'monkey': 2, 'toy': (1, 3)}) is True
	assert matches_class_count_filter(['monkey'], {'monkey': 2}) is False

	p, c, s = filter_predictions_by_threshold(
		[[(0, 0), (1, 0), (1, 1)], [(2, 2), (3, 2), (3, 3)]],
		['monkey', 'monkey'],
		[0.35, 0.88],
		0.5,
	)
	assert len(p) == 1 and s == [0.88]


def test_sam2_service_real_punch_point_and_box(tmp_path):
	tiny_dir = '/Users/alexanderchumak/Documents/ye_lab/sam2 models/tiny'
	src_punch = '/Users/alexanderchumak/Documents/ye_lab/1C_A/punch01_0.jpg'
	if not (os.path.isdir(tiny_dir) and os.path.isfile(src_punch)):
		pytest.skip('Local SAM2 tiny or Punch sample frame not present')

	dst_punch = tmp_path / 'punch01_0.jpg'
	shutil.copy2(src_punch, dst_punch)

	svc = SAM2Service(max_cache=3)
	ok = svc.load(
		os.path.join(tiny_dir, 'sam2.1_hiera_t.yaml'),
		os.path.join(tiny_dir, 'sam2.1_hiera_tiny.pt'),
		prefer_mps=True,
	)
	assert ok, f'SAM2 failed to load: {svc.last_error}'

	# Point prompt roughly centered on Punch in 1920x1080 punch01_0.jpg
	poly_pt, mask_pt, score_pt = svc.predict_points(str(dst_punch), fg_points=[(1150, 620)], bg_points=[(300, 300)])
	assert mask_pt is not None
	assert len(poly_pt) >= 3
	assert score_pt > 0.0

	# Box prompt around Punch (reuses cached embedding!)
	poly_box, mask_box, score_box = svc.predict_box(str(dst_punch), box_xyxy=(900, 220, 1460, 1000))
	assert mask_box is not None
	assert len(poly_box) >= 3
	assert score_box > 0.0

	svc.unload()
	assert not svc.is_loaded


def test_sam2_service_rejects_git_lfs_pointer(tmp_path):
	pt = tmp_path / 'sam2.1_hiera_large.pt'
	cfg = tmp_path / 'sam2.1_hiera_l.yaml'
	pt.write_bytes(
		b'version https://git-lfs.github.com/spec/v1\n'
		b'oid sha256:0000\nsize 898083611\n'
	)
	cfg.write_text('model: {}')
	svc = SAM2Service()
	assert svc.load(str(cfg), str(pt)) is False
	assert svc.last_error is not None
	assert 'Git LFS pointer' in svc.last_error


def test_canvas_defers_fit_until_real_size(tmp_path):
	import cv2
	import wx
	from EZannot.editor_canvas import AnnotationCanvas

	img_path = tmp_path / 'sample.jpg'
	cv2.imwrite(str(img_path), np.zeros((1080, 1920, 3), dtype=np.uint8))

	app = wx.App.Get() or wx.App(False)
	frame = wx.Frame(None, size=(1200, 800))
	canvas = AnnotationCanvas(frame)
	canvas.SetClientSize((20, 20))
	canvas.set_image('sample.jpg', str(img_path), auto_fit=True)
	assert canvas._needs_initial_fit is True
	assert canvas.scale == 1.0  # did NOT clamp to tiny 0.08 scale

	canvas.SetClientSize((1000, 700))
	canvas.fit_to_view()
	assert canvas._needs_initial_fit is False
	assert 0.45 < canvas.scale < 0.60
	frame.Destroy()
	_ = app


def test_sort_recent_natural_and_clamp_count_range():
	states = {
		'f2.jpg': ImageState(status=STATUS_ANNOTATED, updated_at='2026-12-20T09:00:00+00:00'),
		'f10.jpg': ImageState(status=STATUS_ANNOTATED, updated_at='2026-12-20T12:00:00+00:00'),
		'f1.jpg': ImageState(status=STATUS_ANNOTATED, updated_at=''),
	}
	paths = ['/x/f10.jpg', '/x/f2.jpg', '/x/f1.jpg']
	assert [os.path.basename(p) for p in sort_queue_paths(paths, states, SORT_FILENAME)] == ['f1.jpg', 'f2.jpg', 'f10.jpg']
	assert [os.path.basename(p) for p in sort_queue_paths(paths, states, SORT_RECENT)] == ['f10.jpg', 'f2.jpg', 'f1.jpg']

	assert clamp_count_range(0, 1) == (0, 1)
	assert clamp_count_range(3, 1) == (3, 3)
	assert clamp_count_range(-2, None) == (0, None)
	assert clamp_count_range(2, 50, limit=10) == (2, 10)
