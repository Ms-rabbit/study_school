#!/usr/bin/env python3
"""Visualise two opposing ROHands rotating a six-colour cube."""

from __future__ import annotations

import argparse,json,os,platform,sys,time
from dataclasses import asdict
from pathlib import Path

import mujoco
import numpy as np

from bimanual_cube import BimanualCubeSimulation,COLOURS
from bimanual_cube.expert import expert_target


def controller(sim: BimanualCubeSimulation,model=None,residual_scale: float=.25) -> np.ndarray:
    """Rate-limited expert prior plus an optional learned residual policy."""
    residual=np.zeros(12)
    if model is not None:
        residual,_=model.predict(sim.observation(),deterministic=True)
    desired=np.clip(expert_target(sim.elapsed)+residual_scale*np.asarray(residual),0,1)
    return sim.last_action+np.clip(desired-sim.last_action,-.025,.025)


def args():
    p=argparse.ArgumentParser();p.add_argument("--headless",action="store_true");p.add_argument("--episodes",type=int,default=20)
    p.add_argument("--seed",type=int,default=13);p.add_argument("--target",choices=("random",*COLOURS),default="random")
    p.add_argument("--target-mode",choices=("easy","random"),default="easy")
    p.add_argument("--model",type=Path,help="PPO .zip model; omitted means physics expert prior only")
    p.add_argument("--residual-scale",type=float,default=.25,
        help="scale of learned correction around the contact trajectory")
    p.add_argument("--single-window",action="store_true",
        help="disable the separate fixed-camera window")
    p.add_argument("--show-contacts",action="store_true",
        help="show MuJoCo contact markers in the movable 3-D viewer")
    return p.parse_args()


def ensure_viewer():
    if platform.system()=="Darwin" and not os.environ.get("MJPYTHON_BIN"):
        executable=Path(sys.executable).with_name("mjpython")
        if not executable.is_file():raise RuntimeError(f"missing {executable}")
        os.execv(str(executable),[str(executable),*sys.argv])


def episode(sim,target,target_mode,model=None,residual_scale=.25):
    sim.reset(target,target_mode);done=False;info={"termination_reason":"time_limit"}
    while not done:
        _,_,terminated,truncated,info=sim.step(controller(sim,model,residual_scale));done=terminated or truncated
    return sim.result(str(info["termination_reason"]))


def main():
    a=args();target=None if a.target=="random" else a.target;sim=BimanualCubeSimulation(a.seed);model=None
    if a.model:
        from stable_baselines3 import PPO
        model=PPO.load(a.model)
    if a.headless:
        results=[episode(sim,target,a.target_mode,model,a.residual_scale) for _ in range(a.episodes)]
        print(json.dumps({"physics_only":True,"model":str(a.model) if a.model else None,"episodes":len(results),"successes":sum(x.success for x in results),
            "results":[asdict(x) for x in results]},indent=2));return 0
    ensure_viewer();import mujoco.viewer
    observation,reset=sim.reset(target,a.target_mode);print(f"initial={reset['initial_top_colour']} target={reset['target_colour']}")
    camera=mujoco.mj_name2id(sim.model,mujoco.mjtObj.mjOBJ_CAMERA,"camera_environment");completed=successes=0
    with mujoco.viewer.launch_passive(sim.model,sim.data) as viewer:
        # The standard MuJoCo window is deliberately left as a free camera.
        viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:]=sim.cube_position
        viewer.cam.distance=.48;viewer.cam.azimuth=90;viewer.cam.elevation=-18
        viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=a.show_contacts

        fixed_window=None
        if not a.single_window:
            from bimanual_cube.fixed_camera_window import FixedCameraProcess
            fixed_window=FixedCameraProcess(sim.data.qpos,sim.model.geom_rgba[sim.indicator_id])
            print("views=two: movable 3-D viewer + fixed environment camera")
        try:
            while viewer.is_running() and completed<a.episodes:
                started=time.monotonic();_,_,terminated,truncated,info=sim.step(controller(sim,model,a.residual_scale));viewer.sync()
                if fixed_window is not None:
                    fixed_window.send(sim.data.qpos,sim.model.geom_rgba[sim.indicator_id])
                if terminated or truncated:
                    completed+=1;successes+=int(info["success"]);print(f"episode={completed} target={info['target_colour']} top={info['top_colour']} result={info['termination_reason']} contacts=L{info['left_contacts']}/R{info['right_contacts']} rate={successes/completed:.1%}")
                    time.sleep(.5);_,reset=sim.reset(target,a.target_mode);print(f"initial={reset['initial_top_colour']} target={reset['target_colour']}")
                delay=sim.control_dt-(time.monotonic()-started)
                if delay>0:time.sleep(delay)
        finally:
            if fixed_window is not None:fixed_window.close()
    return 0


if __name__=="__main__":raise SystemExit(main())
