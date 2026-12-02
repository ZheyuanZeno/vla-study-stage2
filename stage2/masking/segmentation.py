"""NumPy-2-safe MuJoCo segmentation and BDDL/subtree semantic resolution for external and wrist cameras."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import mujoco
import numpy as np
import torch
from libero.libero import get_libero_path
from robosuite import macros
from robosuite.utils.binding_utils import _MjSim_render_lock
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING

GEOM_TYPE = int(mujoco.mjtObj.mjOBJ_GEOM)


@dataclass(frozen=True)
class SceneSemantics:
    manipulated_object: str
    placement_destination: str
    geom_owners: dict[int, str]
    object_geom_ids: dict[str, list[int]]
    robot_geom_ids: frozenset[int]
    table_geom_ids: frozenset[int]
    bddl_path: str
    bddl_sha256: str
    instruction: str


def decode_id_rgb(rgb):
    wide = np.asarray(rgb, dtype=np.int32)
    return wide[..., 0] + wide[..., 1] * 256 + wide[..., 2] * 65536


def render_segmentation(env, camera='agentview'):
    """Render (H, W, 2) int32 (objtype, objid) segmentation without robosuite uint8*256 overflow."""
    sim = env._env.sim
    width, height = env.observation_width, env.observation_height
    ctx = sim._render_context_offscreen
    with _MjSim_render_lock:
        if hasattr(ctx, 'gl_ctx') and hasattr(ctx.gl_ctx, 'make_current'):
            ctx.gl_ctx.make_current()
        ctx.render(width=width, height=height, camera_id=sim.model.camera_name2id(camera), segmentation=True)
        codes = decode_id_rgb(ctx.read_pixels(width, height, segmentation=False))
        mapping = np.full((ctx.scn.ngeom + 1, 2), -1, dtype=np.int32)
        for i in range(ctx.scn.ngeom):
            geom = ctx.scn.geoms[i]
            if geom.segid != -1:
                mapping[geom.segid + 1] = (geom.objtype, geom.objid)
        codes[codes >= len(mapping)] = 0
        segmentation = mapping[codes]
    convention = IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
    return segmentation[::convention].copy()


def policy_segmentation(raw, size=(512, 512)):
    """Align raw robosuite segmentation with LiberoProcessorStep (180-deg flip) and SmolVLA 512x512 resize."""
    rotated = np.flip(raw, axis=(0, 1)).copy()
    return torch.nn.functional.interpolate(
        torch.as_tensor(rotated).permute(2, 0, 1)[None].float(), size=size, mode='nearest'
    )[0].permute(1, 2, 0).numpy().astype(np.int32)


def _subtree_owners(model, root_to_name):
    owners = {}
    for geom_id, body in enumerate(model.geom_bodyid):
        cur = int(body)
        while cur and cur not in root_to_name:
            cur = int(model.body_parentid[cur])
        if cur in root_to_name:
            owners[int(geom_id)] = root_to_name[cur]
    return owners


def resolve_task_objects(env, task, table_geom_names=('table_visual',)):
    """Resolve manipulated object and placement destination from BDDL, plus object/robot/table subtrees."""
    bddl = Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file
    bddl_bytes = bddl.read_bytes()
    text = re.sub(r';[^\n]*', '', bddl_bytes.decode('utf-8'))
    if '(:goal' not in text:
        raise ValueError(f'Missing (:goal section in {bddl}')
    goal = text.split('(:goal', 1)[1]
    pairs = re.findall(r'\(On\s+([^\s()]+)\s+([^\s()]+)\s*\)', goal)
    if len(pairs) != 1:
        raise ValueError(f'Expected unique (On obj dest) goal predicate in {bddl}, got {pairs}')
    manipulated_object, placement_destination = pairs[0]

    base_env = env._env.env
    model = env._env.sim.model
    obj_roots = {model.body_name2id(obj.root_body): name for name, obj in base_env.objects_dict.items()}
    geom_owners = _subtree_owners(model, obj_roots)
    object_geom_ids = {name: [] for name in sorted(base_env.objects_dict)}
    for geom_id, name in geom_owners.items():
        object_geom_ids[name].append(geom_id)

    if manipulated_object not in object_geom_ids or not object_geom_ids[manipulated_object]:
        raise ValueError(f'Manipulated object {manipulated_object} has no geoms in scene')
    if placement_destination not in object_geom_ids or not object_geom_ids[placement_destination]:
        raise ValueError(f'Placement destination {placement_destination} has no geoms in scene')

    robot_roots = {model.body_name2id(robot.robot_model.root_body): f'robot_{idx}'
                   for idx, robot in enumerate(base_env.robots)}
    robot_geom_ids = frozenset(_subtree_owners(model, robot_roots).keys())

    table_set = set(table_geom_names)
    table_geom_ids = frozenset(
        i for i in range(model.ngeom) if model.geom_id2name(i) in table_set
    )
    if not table_geom_ids:
        raise ValueError(f'Missing table geoms {table_geom_names}')

    return SceneSemantics(
        manipulated_object=manipulated_object,
        placement_destination=placement_destination,
        geom_owners=geom_owners,
        object_geom_ids={k: sorted(v) for k, v in object_geom_ids.items()},
        robot_geom_ids=robot_geom_ids,
        table_geom_ids=table_geom_ids,
        bddl_path=str(bddl),
        bddl_sha256=hashlib.sha256(bddl_bytes).hexdigest(),
        instruction=task.language,
    )


def extract_semantic_masks(seg, semantics):
    """Build 2D boolean masks on a policy-aligned segmentation map."""
    valid = seg[..., 0] == GEOM_TYPE
    ids = seg[..., 1]

    def mask_for(geom_ids):
        if not geom_ids:
            return np.zeros(seg.shape[:2], dtype=bool)
        return valid & np.isin(ids, list(geom_ids))

    per_object = {
        name: mask_for(gids) for name, gids in semantics.object_geom_ids.items()
    }
    manip = per_object[semantics.manipulated_object]
    dest = per_object[semantics.placement_destination]
    both = manip | dest
    return {
        'manipulated_object': manip,
        'placement_destination': dest,
        'both': both,
        'task_involved': both,
        'robot': mask_for(semantics.robot_geom_ids),
        'tabletop': mask_for(semantics.table_geom_ids),
        'per_object': per_object,
    }
