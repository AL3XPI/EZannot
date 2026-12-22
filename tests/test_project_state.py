import json
import os
import cv2
import numpy as np

from EZannot.project_state import (
	PROJECT_FILENAME,
	DRAFT_ANNOTATIONS_FILENAME,
	STATUS_PENDING,
	STATUS_AI_SUGGESTED,
	STATUS_ANNOTATED,
	STATUS_REVIEW,
	STATUS_NO_SUBJECT,
	ClassSpec,
	ImageState,
	ProjectState,
	RecentProjectsStore,
	reconcile_images,
	discover_sam2_models,
	reset_project_folder,
)


def _touch_img(path):
	img = np.zeros((64, 64, 3), dtype=np.uint8)
	cv2.imwrite(str(path), img)


def test_project_state_save_and_resume_round_trip(tmp_path):
	for name in ('f1.jpg', 'f2.jpg', 'f3.jpg', 'f4.jpg'):
		_touch_img(tmp_path / name)

	state = ProjectState(
		project_name='punch_v1',
		image_dir=str(tmp_path),
		export_dir=str(tmp_path / 'export'),
		pool_dir=str(tmp_path / 'pool'),
		sam2_model_dir='/fake/sam2/tiny',
		last_queue=STATUS_REVIEW,
		last_image='f3.jpg',
		flywheel_round=2,
	)
	state.set_classes_from_names(['punch', 'other_monkey'])
	state.image_states = {
		'f1.jpg': ImageState(status=STATUS_ANNOTATED, source='human'),
		'f2.jpg': ImageState(status=STATUS_AI_SUGGESTED, source='round_2', confidences=[0.91, 0.42]),
		'f3.jpg': ImageState(status=STATUS_REVIEW, source='human', notes='check tail'),
		'f4.jpg': ImageState(status=STATUS_NO_SUBJECT, source='human'),
	}
	info = {
		'f1.jpg': {'polygons': [[(1, 1), (20, 1), (20, 20)]], 'class_names': ['punch']},
		'f2.jpg': {
			'polygons': [[(2, 2), (12, 2), (12, 12)], [(30, 30), (50, 30), (50, 50)]],
			'class_names': ['punch', 'other_monkey'],
			'confidences': [0.91, 0.42],
		},
		'f3.jpg': {'polygons': [[(5, 5), (15, 5), (15, 15)]], 'class_names': ['punch']},
		'f4.jpg': {'polygons': [], 'class_names': []},
	}

	proj_path, draft_path = state.save(information=info)
	assert os.path.isfile(proj_path)
	assert os.path.isfile(draft_path)
	# Does NOT pollute final annotations.json
	assert not os.path.exists(tmp_path / 'annotations.json')

	loaded, loaded_info, recovered = ProjectState.load(str(tmp_path))
	assert recovered is False
	assert loaded.project_name == 'punch_v1'
	assert loaded.last_queue == STATUS_REVIEW
	assert loaded.last_image == 'f3.jpg'
	assert loaded.flywheel_round == 2
	assert loaded.class_names == ['punch', 'other_monkey']
	assert loaded.image_states['f2.jpg'].confidences == [0.91, 0.42]
	assert loaded.image_states['f3.jpg'].notes == 'check tail'
	assert loaded.image_states['f4.jpg'].status == STATUS_NO_SUBJECT
	assert loaded_info['f1.jpg']['class_names'] == ['punch']
	assert loaded_info['f2.jpg']['confidences'] == [0.91, 0.42]


def test_project_state_recovers_from_corrupted_primary_json(tmp_path):
	_touch_img(tmp_path / 'a.jpg')
	state = ProjectState(project_name='recover_me', image_dir=str(tmp_path))
	state.set_classes_from_names(['subject'])
	state.image_states['a.jpg'] = ImageState(status=STATUS_ANNOTATED)
	info = {'a.jpg': {'polygons': [[(1, 1), (10, 1), (10, 10)]], 'class_names': ['subject']}}

	# Save twice so .bak exists
	state.save(information=info)
	state.project_name = 'recover_me_v2'
	state.save(information=info)

	# Corrupt primary project JSON
	(tmp_path / PROJECT_FILENAME).write_text('{corrupt json!!!')
	(tmp_path / DRAFT_ANNOTATIONS_FILENAME).write_text('{bad')

	loaded, loaded_info, recovered = ProjectState.load(str(tmp_path))
	assert recovered is True
	assert loaded.project_name == 'recover_me'
	assert loaded_info['a.jpg']['class_names'] == ['subject']


def test_project_state_seeds_from_legacy_coco_json(tmp_path):
	_touch_img(tmp_path / 'img1.jpg')
	_touch_img(tmp_path / 'img2.jpg')
	_touch_img(tmp_path / 'img3.jpg')
	coco = {
		'categories': [{'id': 1, 'name': 'mouse'}],
		'images': [
			{'id': 0, 'file_name': 'img1.jpg', 'width': 64, 'height': 64},
			{'id': 1, 'file_name': 'img2.jpg', 'width': 64, 'height': 64},
		],
		'annotations': [
			{'id': 0, 'image_id': 0, 'category_id': 1, 'segmentation': [[2, 2, 20, 2, 20, 20]]},
		],
	}
	(tmp_path / 'annotations.json').write_text(json.dumps(coco))

	state, info, recovered = ProjectState.load(str(tmp_path))
	assert recovered is False
	assert state.class_names == ['mouse']
	paths = reconcile_images(state, info)
	assert len(paths) == 3
	assert state.image_states['img1.jpg'].status == STATUS_ANNOTATED
	assert state.image_states['img2.jpg'].status == STATUS_NO_SUBJECT
	assert state.image_states['img3.jpg'].status == STATUS_PENDING


def test_reconcile_images_handles_added_and_removed_files(tmp_path):
	_touch_img(tmp_path / 'stay.jpg')
	_touch_img(tmp_path / 'new.jpg')
	state = ProjectState(project_name='sync', image_dir=str(tmp_path))
	state.image_states['stay.jpg'] = ImageState(status=STATUS_ANNOTATED)
	state.image_states['gone.jpg'] = ImageState(status=STATUS_REVIEW)
	info = {'stay.jpg': {'polygons': [[(1, 1), (5, 1), (5, 5)]], 'class_names': ['x']}}

	paths = reconcile_images(state, info)
	assert [os.path.basename(p) for p in paths] == ['new.jpg', 'stay.jpg']
	assert 'gone.jpg' not in state.image_states
	assert state.image_states['new.jpg'].status == STATUS_PENDING
	assert state.image_states['stay.jpg'].status == STATUS_ANNOTATED


def test_recent_projects_store_isolated(tmp_path, monkeypatch):
	monkeypatch.setenv('EZANNOT_CONFIG_DIR', str(tmp_path / 'cfg'))
	store = RecentProjectsStore()
	assert store.recent_projects == []

	s1 = ProjectState(project_name='proj1', image_dir=str(tmp_path / 'p1'), sam2_model_dir='/models/tiny')
	s1.image_states['a.jpg'] = ImageState(status=STATUS_ANNOTATED)
	store.record_project(s1, total_images=10)

	store2 = RecentProjectsStore()
	assert len(store2.recent_projects) == 1
	assert store2.recent_projects[0]['project_name'] == 'proj1'
	assert store2.recent_projects[0]['annotated'] == 1
	assert store2.default_sam2_model_dir == '/models/tiny'

	store2.remove_project(str(tmp_path / 'p1'))
	assert store2.recent_projects == []


def test_discover_sam2_models_finds_pt_and_yaml(tmp_path):
	model_dir = tmp_path / 'tiny_test'
	model_dir.mkdir()
	(model_dir / 'sam2.1_hiera_tiny.pt').write_bytes(b'\x80\x02' + b'\x00' * 2048)
	(model_dir / 'sam2.1_hiera_t.yaml').write_text('model: {}')
	found = discover_sam2_models(extra_dirs=[str(tmp_path)])
	matching = [f for f in found if os.path.realpath(f[1]) == os.path.realpath(str(model_dir))]
	assert len(matching) == 1
	assert matching[0][2].endswith('sam2.1_hiera_tiny.pt')
	assert matching[0][3].endswith('sam2.1_hiera_t.yaml')


def test_discover_sam2_skips_git_lfs_pointers_and_deduplicates(tmp_path):
	lfs_dir = tmp_path / 'lfs_stub'
	lfs_dir.mkdir()
	(lfs_dir / 'sam2.1_hiera_large.pt').write_bytes(
		b'version https://git-lfs.github.com/spec/v1\n'
		b'oid sha256:2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318\n'
		b'size 898083611\n'
	)
	(lfs_dir / 'sam2.1_hiera_l.yaml').write_text('model: {}')

	real_dir = tmp_path / 'real_tiny'
	real_dir.mkdir()
	(real_dir / 'sam2.1_hiera_tiny.pt').write_bytes(b'\x80\x02' + b'\x00' * 2048)
	(real_dir / 'sam2.1_hiera_t.yaml').write_text('model: {}')

	link_dir = tmp_path / 'real_tiny_link'
	os.symlink(str(real_dir), str(link_dir))

	found = discover_sam2_models(extra_dirs=[str(tmp_path), str(link_dir), str(real_dir)])
	paths = [os.path.realpath(f[1]) for f in found]
	assert os.path.realpath(str(lfs_dir)) not in paths
	assert paths.count(os.path.realpath(str(real_dir))) == 1
	matching = [f for f in found if os.path.realpath(f[1]) == os.path.realpath(str(real_dir))]
	assert 'MB)' in matching[0][0]


def test_class_count_limits_rename_and_delete(tmp_path):
	state = ProjectState(project_name='edit_cls', image_dir=str(tmp_path))
	state.classes = [
		ClassSpec(name='punch', color=(46, 204, 113), min_count=0, max_count=1),
		ClassSpec(name='test', color=(52, 152, 219)),
		ClassSpec(name='test1', color=(231, 76, 60)),
	]
	assert state.get_class('punch').count_range_label() == '0-1'
	assert state.class_max_counts() == {'punch': 1}
	state.image_states = {
		'f1.jpg': ImageState(status=STATUS_ANNOTATED, updated_at='2026-12-20T10:00:00+00:00'),
		'f2.jpg': ImageState(status=STATUS_ANNOTATED, updated_at='2026-12-20T11:00:00+00:00'),
	}
	info = {
		'f1.jpg': {'polygons': [[(0, 0), (10, 0), (10, 10)]], 'class_names': ['punch']},
		'f2.jpg': {'polygons': [[(1, 1), (9, 1), (9, 9)]], 'class_names': ['test']},
	}
	state.save(information=info)

	loaded, loaded_info, _ = ProjectState.load(str(tmp_path))
	assert loaded.get_class('punch').min_count == 0
	assert loaded.get_class('punch').max_count == 1
	assert loaded.image_states['f2.jpg'].updated_at == '2026-12-20T11:00:00+00:00'

	assert loaded.rename_class('punch', 'Punch', loaded_info) is True
	assert loaded_info['f1.jpg']['class_names'] == ['Punch']
	assert loaded.class_max_counts() == {'Punch': 1}

	removed = loaded.delete_class('test', loaded_info, delete_polygons=True)
	assert removed == 1
	assert loaded.image_states['f2.jpg'].status == STATUS_PENDING
	assert 'test' not in loaded.class_names


def test_reset_project_folder_preserves_images_and_annotations_json(tmp_path, monkeypatch):
	monkeypatch.setenv('EZANNOT_CONFIG_DIR', str(tmp_path / 'cfg'))
	proj = tmp_path / 'proj'
	proj.mkdir()
	img = proj / 'frame1.jpg'
	_touch_img(img)
	coco = proj / 'annotations.json'
	coco.write_text('{"images": []}')
	cache = proj / '.ezannot_cache'
	cache.mkdir()
	(cache / 'diversity_descriptors.json').write_text('{}')
	models = proj / 'models' / 'round_1'
	models.mkdir(parents=True)
	(models / 'model_final.pth').write_bytes(b'x')

	state = ProjectState(project_name='r', image_dir=str(proj))
	state.save(information={'frame1.jpg': {'polygons': [[(0, 0), (5, 0), (5, 5)]], 'class_names': ['punch']}})
	RecentProjectsStore().record_project(state, total_images=1)

	reset_project_folder(str(proj), delete_models=False)
	assert not (proj / PROJECT_FILENAME).exists()
	assert not (proj / DRAFT_ANNOTATIONS_FILENAME).exists()
	assert not cache.exists()
	# Preserved
	assert img.is_file()
	assert coco.is_file()
	assert (models / 'model_final.pth').is_file()
	assert RecentProjectsStore().recent_projects == []


def test_recent_projects_prune_missing(tmp_path, monkeypatch):
	monkeypatch.setenv('EZANNOT_CONFIG_DIR', str(tmp_path / 'cfg'))
	exists_dir = tmp_path / 'exists'
	exists_dir.mkdir()
	gone_dir = tmp_path / 'gone'

	store = RecentProjectsStore()
	store.record_project(ProjectState(project_name='ok', image_dir=str(exists_dir)), total_images=1)
	store.record_project(ProjectState(project_name='missing', image_dir=str(gone_dir)), total_images=1)
	assert len(store.recent_projects) == 2

	removed = store.prune_missing()
	assert removed == 1
	assert [r['project_name'] for r in store.recent_projects] == ['ok']
