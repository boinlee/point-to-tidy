"""Editable execution plans. Saving a plan does not dispatch a robot command."""
import json
import os
import time
from pathlib import Path

OBJECTS = {'box_left', 'box_right'}

def read_plan(path):
    path = Path(path)
    if path.exists():
        plan = json.loads(path.read_text(encoding='utf-8'))
        plan.setdefault('tray_lift', False)
        return plan
    return {'order': ['box_right', 'box_left'], 'revision': 0,
            'coordinate_frame': 'execution_camera', 'destination': 'tray',
            'saved': False, 'robot_dispatched': False, 'tray_lift': False}

def save_plan(path, payload):
    order = payload.get('order')
    if not isinstance(order, list) or len(order) != 2 or any(not isinstance(x, str) for x in order) or set(order) != OBJECTS:
        raise ValueError('왼쪽 박스와 오른쪽 박스를 각각 한 번씩 선택하세요.')
    tray_lift = payload.get('tray_lift', False)
    if type(tray_lift) is not bool:
        raise ValueError('트레이 들기 선택은 true 또는 false여야 합니다.')
    old = read_plan(path)
    if type(payload.get('revision')) is not int or payload['revision'] != old['revision']:
        raise RuntimeError('다른 화면에서 순서가 변경됐습니다. 저장된 순서를 다시 불러오세요.')
    plan = {'order': order, 'revision': old['revision'] + 1,
            'coordinate_frame': 'execution_camera', 'destination': 'tray',
            'saved': True, 'robot_dispatched': False, 'tray_lift': tray_lift, 'updated_at': time.time(),
            'actions': [{'step': i + 1, 'action': 'pick_and_place', 'object_id': name, 'destination_id': 'tray'} for i, name in enumerate(order)]}
    if tray_lift:
        plan['actions'].append({'step': 3, 'action': 'lift', 'object_id': 'tray',
                                'after_steps': [1, 2]})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(temporary, path)
    return plan
