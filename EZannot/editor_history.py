"""Undo/Redo history stack for the unified EZannot editor."""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class HistoryAction:
	action_type: str
	label: str
	images_before: dict[str, dict[str, Any]] = field(default_factory=dict)
	images_after: dict[str, dict[str, Any]] = field(default_factory=dict)
	states_before: dict[str, dict[str, Any]] = field(default_factory=dict)
	states_after: dict[str, dict[str, Any]] = field(default_factory=dict)
	active_image: Optional[str] = None
	active_queue: Optional[str] = None


def snapshot_image_payload(information: dict, image_name: str) -> dict[str, Any]:
	rec = information.get(image_name)
	if rec is None:
		return {'_present': False, 'polygons': [], 'class_names': [], 'confidences': []}
	return {
		'_present': True,
		'polygons': copy.deepcopy(rec.get('polygons', [])),
		'class_names': copy.deepcopy(rec.get('class_names', [])),
		'confidences': copy.deepcopy(rec.get('confidences', [])),
	}


def apply_image_payload(information: dict, image_name: str, payload: dict[str, Any]) -> None:
	if not payload.get('_present', True) and not payload.get('polygons'):
		information.pop(image_name, None)
		return
	entry = {
		'polygons': copy.deepcopy(payload.get('polygons', [])),
		'class_names': copy.deepcopy(payload.get('class_names', [])),
	}
	confs = payload.get('confidences') or []
	if confs:
		entry['confidences'] = copy.deepcopy(confs)
	information[image_name] = entry


class UndoRedoStack:
	"""Bounded Undo/Redo stack storing atomic image + status snapshots."""

	def __init__(self, maxlen: int = 50):
		self.maxlen = max(1, int(maxlen))
		self._undo: deque[HistoryAction] = deque(maxlen=self.maxlen)
		self._redo: deque[HistoryAction] = deque(maxlen=self.maxlen)

	@property
	def can_undo(self) -> bool:
		return len(self._undo) > 0

	@property
	def can_redo(self) -> bool:
		return len(self._redo) > 0

	@property
	def undo_count(self) -> int:
		return len(self._undo)

	@property
	def redo_count(self) -> int:
		return len(self._redo)

	def peek_undo_label(self) -> str:
		return self._undo[-1].label if self._undo else ''

	def peek_redo_label(self) -> str:
		return self._redo[-1].label if self._redo else ''

	def push(self, action: HistoryAction) -> None:
		self._undo.append(action)
		self._redo.clear()

	def undo(self) -> Optional[HistoryAction]:
		if not self._undo:
			return None
		action = self._undo.pop()
		self._redo.append(action)
		return action

	def redo(self) -> Optional[HistoryAction]:
		if not self._redo:
			return None
		action = self._redo.pop()
		self._undo.append(action)
		return action

	def clear(self) -> None:
		self._undo.clear()
		self._redo.clear()
