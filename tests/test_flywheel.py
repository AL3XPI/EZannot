import json
import os
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from EZannot.annotator import (
	TrainingCancelledError,
	_ProgressHook,
	build_in_memory_augmentations,
	export_as_labgym_detector,
)
from EZannot.flywheel import (
	AutoAnnotateWorker,
	FLYWHEEL_PRESETS,
	discover_project_models,
	get_preset_iterations,
	prepare_training_stage,
	validate_coco_for_labgym,
)
from EZannot.gui_flywheel import compute_batch_options
from EZannot.project_state import (
	STATUS_AI_SUGGESTED,
	STATUS_ANNOTATED,
	STATUS_NO_SUBJECT,
	STATUS_PENDING,
	ImageState,
	ProjectState,
)


def _write_img(path, w=120, h=90):
	cv2.imwrite(str(path), np.full((h, w, 3), 210, dtype=np.uint8))


def test_flywheel_presets_cpu_vs_cuda():
	assert set(FLYWHEEL_PRESETS.keys()) == {'bootstrap', 'refinement', 'final'}
	assert get_preset_iterations('bootstrap', 'cpu') < get_preset_iterations('bootstrap', 'cuda')
	assert get_preset_iterations('bootstrap', 'cpu') < get_preset_iterations('final', 'cpu')


def test_prepare_training_stage_filters_verified_only(tmp_path):
	proj_dir = tmp_path / 'proj'
	stage_dir = tmp_path / 'stage'
	proj_dir.mkdir()
	for name in ('ann.jpg', 'empty.jpg', 'pending.jpg', 'ai.jpg'):
		_write_img(proj_dir / name)

	state = ProjectState(project_name='p', image_dir=str(proj_dir))
	state.set_classes_from_names(['punch'])
	state.image_states = {
		'ann.jpg': ImageState(status=STATUS_ANNOTATED),
		'empty.jpg': ImageState(status=STATUS_NO_SUBJECT),
		'pending.jpg': ImageState(status=STATUS_PENDING),
		'ai.jpg': ImageState(status=STATUS_AI_SUGGESTED, confidences=[0.8]),
	}
	info = {
		'ann.jpg': {'polygons': [[(10, 10), (60, 10), (60, 60), (10, 60)]], 'class_names': ['punch']},
		'empty.jpg': {'polygons': [], 'class_names': []},
		'ai.jpg': {'polygons': [[(5, 5), (25, 5), (25, 25)]], 'class_names': ['punch'], 'confidences': [0.8]},
	}

	res = prepare_training_stage(state, info, str(stage_dir), aug_methods=[])
	assert res['annotated_count'] == 1
	assert res['no_subject_count'] == 1
	assert res['images_written'] == 2
	assert os.path.isfile(stage_dir / 'ann.jpg')
	assert os.path.isfile(stage_dir / 'empty.jpg')
	assert not os.path.exists(stage_dir / 'ai.jpg')
	assert not os.path.exists(stage_dir / 'pending.jpg')

	val = validate_coco_for_labgym(str(stage_dir), res['json_path'])
	assert val['valid'] is True
	assert val['stats']['images'] == 2
	assert val['stats']['annotations'] == 1


def test_prepare_training_stage_requires_annotated_image(tmp_path):
	proj_dir = tmp_path / 'proj'
	proj_dir.mkdir()
	_write_img(proj_dir / 'empty.jpg')
	state = ProjectState(project_name='p', image_dir=str(proj_dir))
	state.image_states['empty.jpg'] = ImageState(status=STATUS_NO_SUBJECT)
	with pytest.raises(ValueError):
		prepare_training_stage(state, {}, str(tmp_path / 'stage'))


def test_validate_coco_for_labgym_catches_errors(tmp_path):
	bad = {
		'categories': [{'id': 1, 'name': 'monkey'}],
		'images': [{'id': 0, 'file_name': 'missing.jpg', 'width': 100, 'height': 100}],
		'annotations': [{'id': 0, 'image_id': 0, 'category_id': 1, 'segmentation': [[1, 1, 2, 2]]}],
	}
	jp = tmp_path / 'annotations.json'
	jp.write_text(json.dumps(bad))
	val = validate_coco_for_labgym(str(tmp_path), str(jp))
	assert val['valid'] is False
	assert len(val['errors']) >= 2


def test_export_as_labgym_detector_translates_keys(tmp_path):
	ann_dir = tmp_path / 'round_1'
	out_dir = tmp_path / 'labgym_det'
	ann_dir.mkdir()
	(ann_dir / 'model_final.pth').write_bytes(b'weights')
	(ann_dir / 'config.yaml').write_text('MODEL: {}')
	(ann_dir / 'model_parameters.txt').write_text(json.dumps({
		'object_names': ['punch', 'other'],
		'object_mapping': {'0': 'punch', '1': 'other'},
		'inferencing_framesize': 1280,
		'black_background': 1,
	}))

	res = export_as_labgym_detector(str(ann_dir), str(out_dir))
	assert res['animal_names'] == ['punch', 'other']
	assert os.path.isfile(out_dir / 'model_final.pth')
	assert os.path.isfile(out_dir / 'config.yaml')
	out_params = json.loads((out_dir / 'model_parameters.txt').read_text())
	assert out_params['animal_names'] == ['punch', 'other']
	assert out_params['animal_mapping'] == {'0': 'punch', '1': 'other'}
	assert out_params['inferencing_framesize'] == 1280
	assert 'object_names' not in out_params


def test_auto_annotate_worker_retains_confidence_scores(tmp_path):
	ann_dir = tmp_path / 'model'
	ann_dir.mkdir()
	(ann_dir / 'model_parameters.txt').write_text(json.dumps({'object_names': ['punch']}))
	p1 = tmp_path / 'f1.jpg'
	_write_img(p1)

	class FakeAnnotator:
		def load(self, path, kinds):
			self.kinds = kinds

		def predict_image_with_scores(self, img, object_kinds=None, detection_threshold=None, epsilon_ratio=0.005, max_counts=None):
			self.last_max_counts = max_counts
			return [
				{'polygon': [(5, 5), (30, 5), (30, 30)], 'class_name': 'punch', 'score': 0.92},
				{'polygon': [(50, 50), (70, 50), (70, 70)], 'class_name': 'punch', 'score': 0.41},
			]

	worker = AutoAnnotateWorker(str(ann_dir), [str(p1)], score_floor=0.25, max_counts={'punch': 1}, annotator_factory=FakeAnnotator)
	res = worker.run_sync()
	assert 'f1.jpg' in res
	assert res['f1.jpg']['confidences'] == [0.92, 0.41]
	assert len(res['f1.jpg']['polygons']) == 2


def test_predict_image_with_scores_enforces_max_counts_and_resizes():
	import torch
	from types import SimpleNamespace
	from EZannot.annotator import Annotator

	ann = Annotator.__new__(Annotator)
	ann.device = 'cpu'
	ann.object_mapping = {'0': 'punch'}
	ann.inferencing_framesize = 640
	ann._resize_aug = SimpleNamespace(
		get_transform=lambda img: SimpleNamespace(
			apply_image=lambda im: cv2.resize(im, (640, 360)),
		)
	)
	seen_shapes = []

	def fake_inference(inputs):
		inp = inputs[0]
		seen_shapes.append((tuple(inp['image'].shape), inp.get('height'), inp.get('width')))
		# 3 non-overlapping punch masks with scores 0.35, 0.91, 0.62
		masks = np.zeros((3, 108, 192), dtype=bool)
		masks[0, 5:25, 5:25] = True
		masks[1, 30:55, 60:90] = True
		masks[2, 70:95, 130:160] = True
		boxes = np.array([[5, 5, 25, 25], [60, 30, 90, 55], [130, 70, 160, 95]], dtype=np.float32)
		inst = SimpleNamespace(
			pred_masks=torch.tensor(masks),
			pred_boxes=SimpleNamespace(tensor=torch.tensor(boxes)),
			pred_classes=torch.tensor([0, 0, 0]),
			scores=torch.tensor([0.35, 0.91, 0.62]),
		)
		return [{'instances': SimpleNamespace(to=lambda _: inst)}]

	ann.inference = fake_inference
	img = np.zeros((108, 192, 3), dtype=np.uint8)
	preds = ann.predict_image_with_scores(img, object_kinds=['punch'], detection_threshold=0.25, max_counts={'punch': 1})
	# Resized to inferencing_framesize with original H/W passed through
	assert seen_shapes == [((3, 360, 640), 108, 192)]
	# Capped to top 1 by score
	assert len(preds) == 1
	assert abs(preds[0]['score'] - 0.91) < 1e-4


def test_progress_hook_reports_and_cancels():
	seen = []
	stop = threading.Event()
	hook = _ProgressHook(max_iter=10, progress_callback=lambda i, m, l: seen.append((i, m, l)), stop_event=stop)
	hook.trainer = SimpleNamespace(iter=2, storage=SimpleNamespace(latest=lambda: {'total_loss': (0.45, 2)}))
	hook.after_step()
	assert seen == [(3, 10, 0.45)]

	stop.set()
	with pytest.raises(TrainingCancelledError):
		hook.after_step()


def test_ensure_ssl_certificates_sets_certifi_when_missing(monkeypatch):
	import ssl
	from types import SimpleNamespace
	from EZannot.tools import ensure_ssl_certificates

	monkeypatch.delenv('SSL_CERT_FILE', raising=False)
	monkeypatch.delenv('REQUESTS_CA_BUNDLE', raising=False)
	monkeypatch.setattr(ssl, 'get_default_verify_paths', lambda: SimpleNamespace(cafile='/nonexistent/cert.pem'))

	ca = ensure_ssl_certificates()
	assert ca is not None and os.path.isfile(ca)
	assert os.environ.get('SSL_CERT_FILE') == ca
	assert os.environ.get('REQUESTS_CA_BUNDLE') == ca
	ctx = ssl.create_default_context()
	assert ctx.cert_store_stats()['x509_ca'] > 0


def test_build_in_memory_augmentations_applies_to_uint8_image():
	from EZannot.detectron2.data import transforms as T

	augs = build_in_memory_augmentations(
		640,
		['horizontal flipping', 'random brightening', 'random dimming', 'random rotation'],
	)
	assert len(augs) == 5
	aug_list = T.AugmentationList(augs)
	img = np.full((360, 640, 3), 128, dtype=np.uint8)
	aug_input = T.AugInput(img)
	tfms = aug_list(aug_input)
	assert aug_input.image.dtype == np.uint8
	assert aug_input.image.shape[:2] == (360, 640)
	assert tfms is not None


def test_discover_project_models_newest_first(tmp_path):
	models_dir = tmp_path / 'models'
	for name in ('round_1', 'round_3', 'round_2'):
		d = models_dir / name
		d.mkdir(parents=True)
		(d / 'model_final.pth').write_bytes(b'w')
		(d / 'model_parameters.txt').write_text(json.dumps({'object_names': ['punch'], 'inferencing_framesize': 640}))

	found = discover_project_models(str(tmp_path))
	assert [m['name'] for m in found] == ['round_3', 'round_2', 'round_1']
	assert found[0]['object_names'] == ['punch']


def test_warm_start_iterations_and_batch_options():
	assert get_preset_iterations('refinement', 'cpu', warm_start=True) < get_preset_iterations('refinement', 'cpu', warm_start=False)
	assert get_preset_iterations('final', 'cuda', warm_start=True) < get_preset_iterations('final', 'cuda', warm_start=False)

	opts = compute_batch_options(200)
	labels = [lbl for lbl, _ in opts]
	values = [val for _, val in opts]
	assert 'Next 25' in labels and 'Next 50' in labels and 'Next 100' in labels
	assert '10% of Pending (20)' in labels
	assert '25% of Pending (50)' in labels
	assert '50% of Pending (100)' in labels
	assert 'All Pending (200)' in labels and None in values
	assert 'Custom...' in labels and -1 in values

