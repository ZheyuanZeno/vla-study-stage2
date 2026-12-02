"""Physical grasp success tracker using robosuite fingerpad contact and object lift height."""
import numpy as np


class GraspTracker:
    """Track gripper-target fingerpad contact, lift height, and sustained grasp success."""

    def __init__(
        self,
        env,
        manipulated_object: str,
        placement_destination: str,
        lift_threshold_m: float = 0.03,
        min_consecutive_steps: int = 3,
    ):
        self.manipulated_object = manipulated_object
        self.placement_destination = placement_destination
        self.lift_threshold_m = float(lift_threshold_m)
        self.min_consecutive_steps = int(min_consecutive_steps)
        if self.min_consecutive_steps < 1:
            raise ValueError('min_consecutive_steps must be >= 1')

        base_env = env._env.env
        sim = base_env.sim
        self.initial_target_pos = sim.data.get_body_xpos(
            base_env.objects_dict[manipulated_object].root_body
        ).copy()
        self.initial_dest_pos = sim.data.get_body_xpos(
            base_env.objects_dict[placement_destination].root_body
        ).copy()

        self.streak = 0
        self.grasp_success = False
        self.ever_contact_grasp = False
        self.ever_lifted = False
        self.first_contact_step = None
        self.first_lift_step = None
        self.first_grasp_success_step = None
        self.max_target_lift_m = 0.0
        self.total_contact_steps = 0
        self.total_lifted_grasp_steps = 0

    def update(self, env, obs, env_step: int) -> dict:
        base_env = env._env.env
        sim = base_env.sim
        contact = bool(
            base_env._check_grasp(
                gripper=base_env.robots[0].gripper,
                object_geoms=base_env.objects_dict[self.manipulated_object],
            )
        )
        target_pos = sim.data.get_body_xpos(
            base_env.objects_dict[self.manipulated_object].root_body
        ).copy()
        dest_pos = sim.data.get_body_xpos(
            base_env.objects_dict[self.placement_destination].root_body
        ).copy()
        lift_dz = float(target_pos[2] - self.initial_target_pos[2])

        gripper_qpos = np.asarray(obs['robot_state']['gripper']['qpos'], dtype=float).tolist()
        gripper_aperture = (
            float(gripper_qpos[0] - gripper_qpos[1]) if len(gripper_qpos) >= 2 else None
        )

        is_lifted = lift_dz >= self.lift_threshold_m
        is_lifted_grasp = contact and is_lifted

        if contact:
            self.ever_contact_grasp = True
            self.total_contact_steps += 1
            if self.first_contact_step is None:
                self.first_contact_step = int(env_step)

        if is_lifted:
            self.ever_lifted = True
            if self.first_lift_step is None:
                self.first_lift_step = int(env_step)

        if lift_dz > self.max_target_lift_m:
            self.max_target_lift_m = lift_dz

        if is_lifted_grasp:
            self.streak += 1
            self.total_lifted_grasp_steps += 1
            if not self.grasp_success and self.streak >= self.min_consecutive_steps:
                self.grasp_success = True
                self.first_grasp_success_step = int(env_step)
        else:
            self.streak = 0

        return {
            'target_pos': target_pos.tolist(),
            'dest_pos': dest_pos.tolist(),
            'target_lift_dz': lift_dz,
            'gripper_qpos': gripper_qpos,
            'gripper_aperture': gripper_aperture,
            'gripper_contact_target': contact,
            'is_lifted': is_lifted,
            'is_lifted_grasp_step': is_lifted_grasp,
            'grasp_consecutive_steps': self.streak,
        }

    def summary(self, task_success: bool) -> dict:
        return {
            'grasp_success': self.grasp_success,
            'ever_contact_grasp': self.ever_contact_grasp,
            'ever_lifted': self.ever_lifted,
            'grasp_then_failed_task': bool(self.grasp_success and not task_success),
            'first_contact_step': self.first_contact_step,
            'first_lift_step': self.first_lift_step,
            'first_grasp_success_step': self.first_grasp_success_step,
            'max_target_lift_m': float(self.max_target_lift_m),
            'total_contact_steps': self.total_contact_steps,
            'total_lifted_grasp_steps': self.total_lifted_grasp_steps,
            'lift_threshold_m': self.lift_threshold_m,
            'min_consecutive_steps': self.min_consecutive_steps,
        }
