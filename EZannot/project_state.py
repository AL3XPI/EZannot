"""Persistent save-state, crash recovery, recent projects, and SAM2 discovery for EZannot."""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .tools import _atomic_dump_json, normalize_open_polygon, read_annotation

PROJECT_FILENAME = '.ezannot_project.json'
DRAFT_ANNOTATIONS_FILENAME = '.ezannot_draft_annotations.json'
SCHEMA_VERSION = 1

IMAGE_EXTENSIONS = frozenset({'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'})

STATUS_PENDING = 'pending'
STATUS_AI_SUGGESTED = 'ai_suggested'
STATUS_ANNOTATED = 'annotated'
STATUS_REVIEW = 'review'
STATUS_NO_SUBJECT = 'no_subject'

VALID_STATUSES = (
	STATUS_PENDING,
	STATUS_AI_SUGGESTED,
	STATUS_ANNOTATED,
	STATUS_REVIEW,
	STATUS_NO_SUBJECT,
)

STATUS_LABELS = {
	STATUS_PENDING: 'Pending',
	STATUS_AI_SUGGESTED: 'AI-Suggested',
	STATUS_ANNOTATED: 'Annotated',
	STATUS_REVIEW: 'Review',
	STATUS_NO_SUBJECT: 'No Subject',
}

DEFAULT_PALETTE: tuple[tuple[int, int, int], ...] = (
	(46, 204, 113),   # green
	(52, 152, 219),   # blue
	(231, 76, 60),    # red
	(241, 196, 15),   # yellow
	(155, 89, 182),   # purple
	(230, 126, 34),   # orange
	(26, 188, 156),   # teal
	(255, 105, 180),  # pink
	(149, 165, 166),  # slate
)


def utc_now_iso() -> str:
	return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace('+00:00', 'Z')


def default_color_for_index(index: int) -> tuple[int, int, int]:
	return DEFAULT_PALETTE[index % len(DEFAULT_PALETTE)]


def atomic_write_json(path: str, payload: dict, backup: bool = True) -> None:
	_atomic_dump_json(path, payload, backup=backup)


def list_project_images(image_dir: str) -> list[str]:
	"""Return sorted absolute paths to valid image files directly inside image_dir."""
	if not image_dir or not os.path.isdir(image_dir):
		return []
	paths = []
	for name in sorted(os.listdir(image_dir)):
		if name.startswith('.'):
			continue
		ext = os.path.splitext(name)[1].lower()
		if ext in IMAGE_EXTENSIONS:
			full = os.path.join(image_dir, name)
			if os.path.isfile(full):
				paths.append(full)
	return paths


def _read_json_with_backup(path: str) -> tuple[Optional[dict], bool]:
	"""Read JSON from path, falling back to path+'.bak' if corrupted. Returns (data, recovered)."""
	for candidate, recovered in ((path, False), (path + '.bak', True)):
		if not os.path.isfile(candidate):
			continue
		try:
			with open(candidate, 'r') as f:
				data = json.load(f)
			if isinstance(data, dict):
				return data, recovered
		except (json.JSONDecodeError, OSError):
			continue
	return None, False


@dataclass
class ClassSpec:
	name: str
	color: tuple[int, int, int] = (46, 204, 113)
	min_count: int = 0
	max_count: Optional[int] = None

	def to_dict(self) -> dict:
		d: dict = {
			'name': self.name,
			'color': [int(c) for c in self.color[:3]],
			'min_count': max(0, int(self.min_count)),
		}
		d['max_count'] = int(self.max_count) if self.max_count is not None else None
		return d

	@classmethod
	def from_dict(cls, data: dict, fallback_idx: int = 0) -> 'ClassSpec':
		name = str(data.get('name', '')).strip()
		raw_color = data.get('color')
		if isinstance(raw_color, (list, tuple)) and len(raw_color) >= 3:
			color = (int(raw_color[0]), int(raw_color[1]), int(raw_color[2]))
		else:
			color = default_color_for_index(fallback_idx)
		try:
			min_c = max(0, int(data.get('min_count', 0) or 0))
		except (TypeError, ValueError):
			min_c = 0
		raw_max = data.get('max_count', None)
		max_c: Optional[int]
		if raw_max is None:
			max_c = None
		else:
			try:
				max_c = max(min_c, int(raw_max))
			except (TypeError, ValueError):
				max_c = None
		return cls(name=name, color=color, min_count=min_c, max_count=max_c)

	def count_range_label(self) -> str:
		if self.min_count == 0 and self.max_count is None:
			return ''
		hi = 'any' if self.max_count is None else str(self.max_count)
		return f'{self.min_count}-{hi}'


@dataclass
class ImageState:
	status: str = STATUS_PENDING
	source: str = 'human'
	confidences: list[float] = field(default_factory=list)
	notes: str = ''
	updated_at: str = ''

	def to_dict(self) -> dict:
		return {
			'status': self.status if self.status in VALID_STATUSES else STATUS_PENDING,
			'source': self.source,
			'confidences': [float(c) for c in self.confidences],
			'notes': self.notes,
			'updated_at': self.updated_at,
		}

	@classmethod
	def from_dict(cls, data: dict) -> 'ImageState':
		status = str(data.get('status', STATUS_PENDING))
		if status not in VALID_STATUSES:
			status = STATUS_PENDING
		raw_confs = data.get('confidences') or []
		confs = []
		for c in raw_confs:
			try:
				confs.append(float(c))
			except (TypeError, ValueError):
				pass
		return cls(
			status=status,
			source=str(data.get('source', 'human')),
			confidences=confs,
			notes=str(data.get('notes', '')),
			updated_at=str(data.get('updated_at', '') or ''),
		)

	def min_confidence(self) -> Optional[float]:
		return min(self.confidences) if self.confidences else None

	def mean_confidence(self) -> Optional[float]:
		return (sum(self.confidences) / len(self.confidences)) if self.confidences else None


@dataclass
class ProjectState:
	project_name: str
	image_dir: str
	export_dir: str = ''
	pool_dir: str = ''
	sam2_model_dir: str = ''
	active_annotator_dir: str = ''
	classes: list[ClassSpec] = field(default_factory=list)
	aug_methods: list[str] = field(default_factory=list)
	export_only_to_export_folder: bool = True
	last_queue: str = STATUS_PENDING
	last_image: str = ''
	flywheel_round: int = 0
	schema_version: int = SCHEMA_VERSION
	updated_at: str = field(default_factory=utc_now_iso)
	image_states: dict[str, ImageState] = field(default_factory=dict)

	@property
	def color_map(self) -> dict[str, tuple[int, int, int]]:
		return {c.name: c.color for c in self.classes if c.name}

	@property
	def class_names(self) -> list[str]:
		return [c.name for c in self.classes if c.name]

	def set_classes_from_names(self, names: list[str]) -> None:
		existing = self.color_map
		specs = []
		seen = set()
		for i, raw in enumerate(names):
			name = str(raw).strip()
			if not name or name in seen:
				continue
			seen.add(name)
			color = existing.get(name, default_color_for_index(i))
			specs.append(ClassSpec(name=name, color=color))
		self.classes = specs

	def add_class(self, name: str, color: Optional[tuple[int, int, int]] = None) -> ClassSpec:
		cleaned = str(name).strip()
		if not cleaned:
			raise ValueError('Class name cannot be empty.')
		for existing in self.classes:
			if existing.name == cleaned:
				if color is not None:
					existing.color = color
				return existing
		spec = ClassSpec(
			name=cleaned,
			color=color if color is not None else default_color_for_index(len(self.classes)),
		)
		self.classes.append(spec)
		return spec

	def get_class(self, name: str) -> Optional[ClassSpec]:
		for spec in self.classes:
			if spec.name == name:
				return spec
		return None

	def class_max_counts(self) -> dict[str, int]:
		return {c.name: int(c.max_count) for c in self.classes if c.name and c.max_count is not None}

	def rename_class(self, old_name: str, new_name: str, information: Optional[dict] = None) -> bool:
		cleaned = str(new_name).strip()
		if not cleaned or old_name == cleaned:
			return False
		if any(c.name == cleaned for c in self.classes):
			raise ValueError(f'Class "{cleaned}" already exists.')
		target = self.get_class(old_name)
		if target is None:
			return False
		target.name = cleaned
		if information is not None:
			for rec in information.values():
				cls_names = rec.get('class_names')
				if isinstance(cls_names, list):
					rec['class_names'] = [cleaned if c == old_name else c for c in cls_names]
		return True

	def delete_class(self, name: str, information: Optional[dict] = None, delete_polygons: bool = True) -> int:
		if len(self.classes) <= 1:
			raise ValueError('Cannot delete the last remaining class.')
		if not any(c.name == name for c in self.classes):
			return 0
		self.classes = [c for c in self.classes if c.name != name]
		removed_polys = 0
		if delete_polygons and information is not None:
			for img_name, rec in information.items():
				polys = rec.get('polygons') or []
				cls_names = rec.get('class_names') or []
				confs = rec.get('confidences') or []
				new_p, new_c, new_s = [], [], []
				changed = False
				for i, (poly, cname) in enumerate(zip(polys, cls_names)):
					if cname == name:
						removed_polys += 1
						changed = True
						continue
					new_p.append(poly)
					new_c.append(cname)
					if i < len(confs):
						new_s.append(confs[i])
				if changed:
					rec['polygons'] = new_p
					rec['class_names'] = new_c
					if confs:
						rec['confidences'] = new_s
					st = self.image_states.get(img_name)
					if st is not None:
						st.confidences = list(new_s)
						if not new_p and st.status in (STATUS_ANNOTATED, STATUS_AI_SUGGESTED):
							st.status = STATUS_PENDING
		return removed_polys

	def ensure_image_state(self, image_name: str) -> ImageState:
		if image_name not in self.image_states:
			self.image_states[image_name] = ImageState()
		return self.image_states[image_name]

	def status_counts(self, image_names: Optional[list[str]] = None) -> dict[str, int]:
		counts = {s: 0 for s in VALID_STATUSES}
		names = image_names if image_names is not None else list(self.image_states.keys())
		for name in names:
			st = self.image_states.get(name)
			status = st.status if st is not None else STATUS_PENDING
			if status not in counts:
				status = STATUS_PENDING
			counts[status] += 1
		return counts

	def to_dict(self) -> dict:
		return {
			'schema_version': self.schema_version,
			'project_name': self.project_name,
			'image_dir': self.image_dir,
			'export_dir': self.export_dir,
			'pool_dir': self.pool_dir,
			'sam2_model_dir': self.sam2_model_dir,
			'active_annotator_dir': self.active_annotator_dir,
			'classes': [c.to_dict() for c in self.classes],
			'aug_methods': list(self.aug_methods),
			'export_only_to_export_folder': bool(self.export_only_to_export_folder),
			'last_queue': self.last_queue if self.last_queue in VALID_STATUSES else STATUS_PENDING,
			'last_image': self.last_image,
			'flywheel_round': int(self.flywheel_round),
			'updated_at': self.updated_at,
			'image_states': {k: v.to_dict() for k, v in sorted(self.image_states.items())},
		}

	@classmethod
	def from_dict(cls, data: dict, fallback_image_dir: str = '') -> 'ProjectState':
		image_dir = str(data.get('image_dir') or fallback_image_dir)
		project_name = str(data.get('project_name') or os.path.basename(os.path.normpath(image_dir)) or 'untitled')
		raw_classes = data.get('classes') or []
		classes = [
			ClassSpec.from_dict(c, fallback_idx=i)
			for i, c in enumerate(raw_classes)
			if isinstance(c, dict) and str(c.get('name', '')).strip()
		]
		raw_states = data.get('image_states') or {}
		image_states = {
			str(name): ImageState.from_dict(st)
			for name, st in raw_states.items()
			if isinstance(st, dict)
		}
		last_queue = str(data.get('last_queue', STATUS_PENDING))
		if last_queue not in VALID_STATUSES:
			last_queue = STATUS_PENDING
		return cls(
			schema_version=int(data.get('schema_version', SCHEMA_VERSION)),
			project_name=project_name,
			image_dir=image_dir,
			export_dir=str(data.get('export_dir') or ''),
			pool_dir=str(data.get('pool_dir') or ''),
			sam2_model_dir=str(data.get('sam2_model_dir') or ''),
			active_annotator_dir=str(data.get('active_annotator_dir') or ''),
			classes=classes,
			aug_methods=list(data.get('aug_methods') or []),
			export_only_to_export_folder=bool(data.get('export_only_to_export_folder', True)),
			last_queue=last_queue,
			last_image=str(data.get('last_image') or ''),
			flywheel_round=int(data.get('flywheel_round', 0)),
			updated_at=str(data.get('updated_at') or utc_now_iso()),
			image_states=image_states,
		)

	def save(self, project_dir: Optional[str] = None, information: Optional[dict] = None) -> tuple[str, Optional[str]]:
		"""Atomically save .ezannot_project.json and .ezannot_draft_annotations.json."""
		target_dir = project_dir or self.image_dir
		os.makedirs(target_dir, exist_ok=True)
		self.updated_at = utc_now_iso()
		project_path = os.path.join(target_dir, PROJECT_FILENAME)
		atomic_write_json(project_path, self.to_dict(), backup=True)

		draft_path = None
		if information is not None:
			draft_path = os.path.join(target_dir, DRAFT_ANNOTATIONS_FILENAME)
			serial_info = {}
			for img_name, rec in sorted(information.items()):
				polys = rec.get('polygons') or []
				cls_names = rec.get('class_names') or []
				confs = rec.get('confidences') or []
				if not polys and self.image_states.get(img_name, ImageState()).status != STATUS_NO_SUBJECT:
					continue
				serial_info[img_name] = {
					'polygons': [[[int(p[0]), int(p[1])] for p in normalize_open_polygon(poly)] for poly in polys],
					'class_names': [str(c) for c in cls_names],
					'confidences': [float(v) for v in confs] if confs else [],
				}
			payload = {
				'schema_version': SCHEMA_VERSION,
				'updated_at': self.updated_at,
				'information': serial_info,
			}
			atomic_write_json(draft_path, payload, backup=True)

		return project_path, draft_path

	@classmethod
	def load(cls, project_dir: str) -> tuple['ProjectState', dict, bool]:
		"""Load project state and annotations from project_dir.

		Precedence:
		1. .ezannot_project.json (+ .bak fallback if corrupted)
		2. .ezannot_draft_annotations.json (+ .bak fallback) for in-progress annotations
		3. Existing COCO annotations.json to seed legacy folders with no project file yet.

		Returns (project_state, information, recovered_from_backup).
		"""
		project_dir = os.path.abspath(project_dir)
		project_path = os.path.join(project_dir, PROJECT_FILENAME)
		raw_proj, proj_recovered = _read_json_with_backup(project_path)
		recovered = proj_recovered

		if raw_proj is not None:
			state = cls.from_dict(raw_proj, fallback_image_dir=project_dir)
			state.image_dir = project_dir
		else:
			state = cls(
				project_name=os.path.basename(os.path.normpath(project_dir)) or 'untitled',
				image_dir=project_dir,
				export_dir=project_dir + '_export',
			)

		information: dict = {}
		draft_path = os.path.join(project_dir, DRAFT_ANNOTATIONS_FILENAME)
		raw_draft, draft_recovered = _read_json_with_backup(draft_path)
		if raw_draft is not None and isinstance(raw_draft.get('information'), dict):
			recovered = recovered or draft_recovered
			for name, rec in raw_draft['information'].items():
				if not isinstance(rec, dict):
					continue
				polys = [
					[(int(p[0]), int(p[1])) for p in poly if isinstance(p, (list, tuple)) and len(p) >= 2]
					for poly in (rec.get('polygons') or [])
				]
				cls_names = [str(c) for c in (rec.get('class_names') or [])]
				confs = [float(v) for v in (rec.get('confidences') or [])]
				entry = {'polygons': polys, 'class_names': cls_names}
				if confs:
					entry['confidences'] = confs
				information[str(name)] = entry
		else:
			# Seed from existing COCO JSON files if present
			legacy = read_annotation(project_dir, color_map=state.color_map)
			for name, rec in legacy.items():
				information[name] = {
					'polygons': rec.get('polygons', []),
					'class_names': rec.get('class_names', []),
				}
				if not state.classes:
					pass

		# Ensure classes discovered from annotations are registered
		existing_names = set(state.class_names)
		for rec in information.values():
			for cname in rec.get('class_names', []):
				if cname and cname not in existing_names:
					state.add_class(cname)
					existing_names.add(cname)

		# If legacy annotations had classes and no project file existed, seed statuses
		if raw_proj is None:
			for name, rec in information.items():
				if rec.get('polygons'):
					state.image_states[name] = ImageState(status=STATUS_ANNOTATED, source='imported')
				else:
					state.image_states[name] = ImageState(status=STATUS_NO_SUBJECT, source='imported')

		return state, information, recovered


def reconcile_images(project_state: ProjectState, information: dict, image_dir: Optional[str] = None) -> list[str]:
	"""Sync project image_states with actual image files on disk and return sorted image paths."""
	folder = image_dir or project_state.image_dir
	paths = list_project_images(folder)
	names_on_disk = {os.path.basename(p) for p in paths}

	for name in names_on_disk:
		if name not in project_state.image_states:
			polys = information.get(name, {}).get('polygons', [])
			status = STATUS_ANNOTATED if polys else STATUS_PENDING
			project_state.image_states[name] = ImageState(status=status, source='human')
		else:
			st = project_state.image_states[name]
			polys = information.get(name, {}).get('polygons', [])
			# Guard against inconsistent state where annotated/ai_suggested lost all polygons
			if st.status == STATUS_ANNOTATED and not polys:
				st.status = STATUS_PENDING
			elif st.status == STATUS_PENDING and polys:
				st.status = STATUS_ANNOTATED

	# Prune stale entries whose image files were removed from disk
	for stale in list(project_state.image_states.keys()):
		if stale not in names_on_disk:
			del project_state.image_states[stale]

	return paths


def project_exists(folder: str) -> bool:
	return bool(folder) and os.path.isfile(os.path.join(folder, PROJECT_FILENAME))


class RecentProjectsStore:
	"""Persists recent projects and default SAM2 directory in ~/.ezannot/recent_projects.json."""

	MAX_RECENT = 10

	def __init__(self, config_path: Optional[str] = None):
		if config_path is not None:
			self.config_path = config_path
		else:
			cfg_dir = os.environ.get('EZANNOT_CONFIG_DIR') or os.path.join(os.path.expanduser('~'), '.ezannot')
			self.config_path = os.path.join(cfg_dir, 'recent_projects.json')
		self.recent_projects: list[dict] = []
		self.default_sam2_model_dir: str = ''
		self.load()

	def load(self) -> None:
		data, _ = _read_json_with_backup(self.config_path)
		if not data:
			self.recent_projects = []
			self.default_sam2_model_dir = ''
			return
		raw = data.get('recent_projects')
		self.recent_projects = [r for r in raw if isinstance(r, dict) and r.get('image_dir')] if isinstance(raw, list) else []
		self.default_sam2_model_dir = str(data.get('default_sam2_model_dir') or '')

	def save(self) -> None:
		payload = {
			'default_sam2_model_dir': self.default_sam2_model_dir,
			'recent_projects': self.recent_projects[:self.MAX_RECENT],
		}
		atomic_write_json(self.config_path, payload, backup=False)

	def record_project(self, state: ProjectState, total_images: Optional[int] = None) -> None:
		real_dir = os.path.realpath(state.image_dir)
		counts = state.status_counts()
		entry = {
			'project_name': state.project_name,
			'image_dir': state.image_dir,
			'updated_at': state.updated_at or utc_now_iso(),
			'annotated': counts.get(STATUS_ANNOTATED, 0),
			'ai_suggested': counts.get(STATUS_AI_SUGGESTED, 0),
			'no_subject': counts.get(STATUS_NO_SUBJECT, 0),
			'review': counts.get(STATUS_REVIEW, 0),
			'pending': counts.get(STATUS_PENDING, 0),
			'total': int(total_images) if total_images is not None else sum(counts.values()),
		}
		self.recent_projects = [
			r for r in self.recent_projects
			if os.path.realpath(str(r.get('image_dir', ''))) != real_dir
		]
		self.recent_projects.insert(0, entry)
		self.recent_projects = self.recent_projects[:self.MAX_RECENT]
		if state.sam2_model_dir:
			self.default_sam2_model_dir = state.sam2_model_dir
		self.save()

	def remove_project(self, image_dir: str) -> None:
		target = os.path.normcase(os.path.realpath(image_dir))
		self.recent_projects = [
			r for r in self.recent_projects
			if os.path.normcase(os.path.realpath(str(r.get('image_dir', '')))) != target
		]
		self.save()

	def prune_missing(self) -> int:
		before = len(self.recent_projects)
		self.recent_projects = [
			r for r in self.recent_projects
			if r.get('image_dir') and os.path.isdir(str(r.get('image_dir')))
		]
		removed = before - len(self.recent_projects)
		if removed > 0:
			self.save()
		return removed


def reset_project_folder(folder: str, delete_models: bool = False) -> dict:
	"""Reset EZannot project metadata and caches in folder WITHOUT deleting any image files or annotations.json."""
	removed: list[str] = []
	if folder and os.path.isdir(folder):
		for rel in (
			PROJECT_FILENAME,
			PROJECT_FILENAME + '.bak',
			DRAFT_ANNOTATIONS_FILENAME,
			DRAFT_ANNOTATIONS_FILENAME + '.bak',
		):
			p = os.path.join(folder, rel)
			if os.path.isfile(p):
				os.remove(p)
				removed.append(p)
		cache_dir = os.path.join(folder, '.ezannot_cache')
		if os.path.isdir(cache_dir):
			shutil.rmtree(cache_dir)
			removed.append(cache_dir)
		if delete_models:
			models_dir = os.path.join(folder, 'models')
			if os.path.isdir(models_dir):
				shutil.rmtree(models_dir)
				removed.append(models_dir)
	RecentProjectsStore().remove_project(folder)
	return {'folder': folder, 'removed': removed}


def _find_pt_and_yaml(folder: str) -> tuple[Optional[str], Optional[str]]:
	if not folder or not os.path.isdir(folder):
		return None, None
	pt_path = None
	yaml_path = None
	for name in sorted(os.listdir(folder)):
		if name.startswith('.'):
			continue
		full = os.path.join(folder, name)
		if not os.path.isfile(full):
			continue
		if name.endswith('.pt') and pt_path is None:
			pt_path = full
		elif name.endswith('.yaml') and yaml_path is None:
			yaml_path = full
	return pt_path, yaml_path


def is_git_lfs_pointer(path: str) -> bool:
	"""Return True if path is a Git LFS pointer text stub rather than downloaded binary weights."""
	if not path or not os.path.isfile(path):
		return False
	try:
		with open(path, 'rb') as f:
			head = f.read(64)
		return head.startswith(b'version https://git-lfs.github.com/spec/')
	except OSError:
		return False


def is_valid_sam2_checkpoint(pt_path: str) -> bool:
	"""Return True if pt_path is a real downloaded checkpoint (not missing, tiny, or a Git LFS stub)."""
	if not pt_path or not os.path.isfile(pt_path):
		return False
	try:
		if os.path.getsize(pt_path) < 1024:
			return False
	except OSError:
		return False
	return not is_git_lfs_pointer(pt_path)


def _dir_identity(folder: str):
	"""Return a case-insensitive filesystem identity key for deduplicating paths on macOS/Linux/Windows."""
	try:
		st = os.stat(folder)
		return (st.st_dev, st.st_ino)
	except OSError:
		return os.path.normcase(os.path.realpath(folder))


def discover_sam2_models(extra_dirs: Optional[list[str]] = None) -> list[tuple[str, str, str, str]]:
	"""Discover valid local SAM2 model directories containing real .pt weights and a .yaml config.

	Skips Git LFS pointer stubs and deduplicates case-insensitive/symlinked directories.
	Returns list of (display_label, folder_path, checkpoint_pt, config_yaml).
	"""
	pkg_dir = Path(__file__).resolve().parent
	repo_root = pkg_dir.parent
	search_roots = [
		str(repo_root.parent / 'sam2 models'),
		str(repo_root.parent / 'SAM2 models'),
		str(pkg_dir / 'sam2 models'),
		str(repo_root / 'SAM2 models'),
	]
	if extra_dirs:
		for d in extra_dirs:
			if d:
				search_roots.append(d)

	found: list[tuple[str, str, str, str]] = []
	seen_dirs: set = set()

	def consider_folder(folder: str, prefix: str = '') -> None:
		if not folder or not os.path.isdir(folder):
			return
		ident = _dir_identity(folder)
		if ident in seen_dirs:
			return
		pt, cfg = _find_pt_and_yaml(folder)
		if pt and cfg and is_valid_sam2_checkpoint(pt):
			seen_dirs.add(ident)
			size_mb = max(1, int(round(os.path.getsize(pt) / (1024 * 1024))))
			label = f'{prefix}{os.path.basename(os.path.normpath(folder))} ({os.path.basename(pt)}, {size_mb} MB)'
			found.append((label, folder, pt, cfg))

	for root in search_roots:
		if not root or not os.path.isdir(root):
			continue
		consider_folder(root)
		for name in sorted(os.listdir(root)):
			if name.startswith('.') or name in ('__pycache__', '__init__'):
				continue
			sub = os.path.join(root, name)
			if os.path.isdir(sub):
				consider_folder(sub)

	return found
