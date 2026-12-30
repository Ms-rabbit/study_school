import numpy as np
import mujoco

from bimanual_cube import BimanualCubeSimulation
from bimanual_cube.gym_env import GymBimanualCubeEnv


def test_two_official_hands_and_free_cube():
    sim=BimanualCubeSimulation(seed=1)
    assert sim.model.nu==50
    assert sim.model.body_mass[sim.cube_body_id]>.09
    assert sim.model.jnt_type[sim.cube_joint_id]==0


def test_randomised_reset_and_no_solved_target():
    sim=BimanualCubeSimulation(seed=2);offsets=[];actions=[]
    for _ in range(8):
        _,info=sim.reset();offsets.append(info["cube_offset_xyz_m"]);actions.append(info["initial_action"])
        assert info["initial_top_colour"]!=info["target_colour"]
    assert np.std(offsets)>0
    assert np.std(actions)>0


def test_step_is_finite_and_physics_only():
    sim=BimanualCubeSimulation(seed=3);sim.reset()
    _,reward,_,_,info=sim.step(sim.initial_action)
    assert np.isfinite(reward)
    assert info["physics_only"] is True
    assert 0.0 <= info["primary_force_fraction"] <= 1.0
    assert set(info["contact_force_profile_n"]) == {
        f"{side}_{finger}" for side in ("left", "right")
        for finger in ("th", "if", "mf", "rf", "lf", "palm")
    }


def test_collision_proxies_are_physical_but_not_rendered_as_ghost_hands():
    sim=BimanualCubeSimulation(seed=5)
    for geom_id in sim.hand_geoms:
        name=mujoco.mj_id2name(sim.model,mujoco.mjtObj.mjOBJ_GEOM,geom_id)
        assert name and name.endswith("_collision")
        assert sim.model.geom_contype[geom_id] != 0
        assert sim.model.geom_conaffinity[geom_id] != 0
        assert sim.model.geom_rgba[geom_id,3] == 0


def test_gym_adapter_has_rate_limited_twelve_axis_action():
    env=GymBimanualCubeEnv(seed=4);observation,_=env.reset();before=env.command.copy()
    observation,reward,_,_,_=env.step(np.ones(12,dtype=np.float32))
    assert observation.shape==(30,)
    assert np.max(env.command-before)<=.025001
    assert np.isfinite(reward)
