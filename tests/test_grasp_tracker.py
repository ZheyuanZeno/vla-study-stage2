from types import SimpleNamespace
import numpy as np

from stage2.metrics.grasp import GraspTracker


class _FakeData:
    def __init__(self, bowl_z=0.80):
        self.bowl_pos = np.array([0.0, 0.0, bowl_z], dtype=np.float64)
        self.other_pos = np.array([0.1, -0.1, 0.80], dtype=np.float64)
        self.plate_pos = np.array([0.2, 0.1, 0.80], dtype=np.float64)

    def get_body_xpos(self, name):
        if name == 'bowl_body':
            return self.bowl_pos
        if name == 'other_body':
            return self.other_pos
        return self.plate_pos


class _FakeBaseEnv:
    def __init__(self):
        self.sim = SimpleNamespace(data=_FakeData())
        self.objects_dict = {
            'akita_black_bowl_1': SimpleNamespace(root_body='bowl_body'),
            'akita_black_bowl_2': SimpleNamespace(root_body='other_body'),
            'plate_1': SimpleNamespace(root_body='plate_body'),
        }
        self.robots = [SimpleNamespace(gripper='gripper')]
        self.contact = False
        self.other_contact = False

    def _check_grasp(self, gripper, object_geoms):
        if object_geoms.root_body == 'other_body':
            return self.other_contact
        return self.contact


def _make_env():
    base = _FakeBaseEnv()
    return SimpleNamespace(_env=SimpleNamespace(env=base)), base


def _obs(q0=0.04, q1=-0.04):
    return {'robot_state': {'gripper': {'qpos': np.array([q0, q1])}}}


def test_grasp_tracker_requires_sustained_contact_and_lift():
    env, base = _make_env()
    tracker = GraspTracker(env, 'akita_black_bowl_1', 'plate_1', lift_threshold_m=0.03, min_consecutive_steps=3)

    # Step 1: contact only, not lifted
    base.contact = True
    s1 = tracker.update(env, _obs(0.02, -0.02), 1)
    assert s1['gripper_contact_target'] is True
    assert s1['is_lifted'] is False
    assert tracker.grasp_success is False

    # Step 2: lifted, no contact
    base.contact = False
    base.sim.data.bowl_pos[2] = 0.85
    s2 = tracker.update(env, _obs(0.02, -0.02), 2)
    assert s2['is_lifted'] is True
    assert s2['is_lifted_grasp_step'] is False
    assert tracker.grasp_success is False

    # Steps 3, 4: only 2 consecutive lifted-grasp steps -> still False
    base.contact = True
    tracker.update(env, _obs(0.015, -0.015), 3)
    tracker.update(env, _obs(0.015, -0.015), 4)
    assert tracker.grasp_success is False

    # Step 5 breaks streak; steps 6,7,8 establish 3 consecutive steps -> True
    base.contact = False
    tracker.update(env, _obs(0.015, -0.015), 5)
    base.contact = True
    tracker.update(env, _obs(0.015, -0.015), 6)
    tracker.update(env, _obs(0.015, -0.015), 7)
    s8 = tracker.update(env, _obs(0.015, -0.015), 8)
    assert s8['grasp_consecutive_steps'] == 3
    summary = tracker.summary(task_success=False)
    assert summary['grasp_success'] is True
    assert summary['grasp_then_failed_task'] is True
    assert summary['first_contact_step'] == 1
    assert summary['first_lift_step'] == 2
    assert summary['first_grasp_success_step'] == 8
    assert summary['wrong_object_grasp_success'] is False


def test_grasp_tracker_detects_wrong_object_grasp():
    env, base = _make_env()
    tracker = GraspTracker(env, 'akita_black_bowl_1', 'plate_1', lift_threshold_m=0.03, min_consecutive_steps=2)
    base.other_contact = True
    base.sim.data.other_pos[2] = 0.85
    tracker.update(env, _obs(0.01, -0.01), 1)
    s2 = tracker.update(env, _obs(0.01, -0.01), 2)
    assert s2['wrong_object_grasp_success'] is True
    assert s2['wrong_object_grasped_name'] == 'akita_black_bowl_2'


def test_grasp_tracker_any_finger_contact_vs_fingerpad_grasp():
    env, base = _make_env()
    base.robots = [SimpleNamespace(gripper=SimpleNamespace(important_geoms={'left_finger': ['lf'], 'right_finger': ['rf']}))]
    base.objects_dict['akita_black_bowl_1'] = SimpleNamespace(root_body='bowl_body', contact_geoms=['bowl_c'])
    base.check_contact = lambda g, o: True

    tracker = GraspTracker(env, 'akita_black_bowl_1', 'plate_1', lift_threshold_m=0.03, min_consecutive_steps=2)
    base.contact = False
    base.sim.data.bowl_pos[2] = 0.85
    s1 = tracker.update(env, _obs(0.01, -0.01), 1)
    s2 = tracker.update(env, _obs(0.01, -0.01), 2)
    assert s1['gripper_fingerpad_contact_target'] is False
    assert s2['gripper_any_finger_contact_target'] is True
    summary = tracker.summary(task_success=True)
    assert summary['grasp_success'] is True
    assert summary['fingerpad_grasp_success'] is False
