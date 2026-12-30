#!/usr/bin/env python3
"""Record a deterministic, strictly successful pure-contact Demo 1.3 run."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from bimanual_cube import BimanualCubeSimulation
from bimanual_cube.expert import expert_target


COLOUR_BGR={
    "red":(30,30,235),"orange":(10,115,245),"green":(50,205,60),
    "blue":(235,90,35),"white":(235,235,235),"yellow":(25,210,240),
}


def parse_args():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,default=Path("videos/demo_1_3_thumb_index_strict_success.mp4"))
    p.add_argument("--seed",type=int,default=123456)
    p.add_argument("--episode-index",type=int,
        help="zero-based episode; omitted searches deterministically for a strict success")
    p.add_argument("--search-episodes",type=int,default=100)
    p.add_argument("--model",type=Path,
        default=Path("runs/ppo_bimanual_geomonly_strict3deg/best/best_model.zip"))
    p.add_argument("--residual-scale",type=float,default=.25)
    p.add_argument("--fps",type=int,default=30)
    p.add_argument("--width",type=int,default=960)
    p.add_argument("--height",type=int,default=720)
    return p.parse_args()


def command(sim: BimanualCubeSimulation,model,residual_scale: float) -> np.ndarray:
    residual,_=model.predict(sim.observation(),deterministic=True)
    desired=np.clip(expert_target(sim.elapsed)+residual_scale*np.asarray(residual),0,1)
    return sim.last_action+np.clip(desired-sim.last_action,-.025,.025)


def run_without_render(sim: BimanualCubeSimulation,model,residual_scale: float) -> bool:
    sim.reset(None,"easy");done=False
    while not done:
        _,_,terminated,truncated,info=sim.step(command(sim,model,residual_scale));done=terminated or truncated
    return bool(info["success"])


def annotate(rgb: np.ndarray,sim: BimanualCubeSimulation,info: dict,title: bool=False) -> np.ndarray:
    frame=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    shade=frame.copy();cv2.rectangle(shade,(20,18),(frame.shape[1]-20,128),(8,12,22),-1)
    cv2.addWeighted(shade,.72,frame,.28,0,frame)
    target=str(info["target_colour"]);top=str(info.get("top_colour") or info.get("initial_top_colour","unknown"))
    error=np.degrees(np.arccos(np.clip(sim.target_alignment,-1,1)))
    cv2.putText(frame,"DEMO 1.3  |  BIMANUAL CUBE REORIENTATION",(42,52),
        cv2.FONT_HERSHEY_DUPLEX,.72,(245,245,245),1,cv2.LINE_AA)
    cv2.rectangle(frame,(43,70),(77,104),COLOUR_BGR[target],-1)
    cv2.putText(frame,f"TARGET  {target.upper()}    TOP  {top.upper()}    ERROR  {error:4.1f} deg",
        (92,96),cv2.FONT_HERSHEY_SIMPLEX,.65,(225,230,240),2,cv2.LINE_AA)
    if title:
        cv2.putText(frame,"PURE CONTACT PHYSICS  |  NO ADHESION",(42,frame.shape[0]-42),
            cv2.FONT_HERSHEY_SIMPLEX,.65,(210,220,235),2,cv2.LINE_AA)
    return frame


def add_success_banner(frame: np.ndarray) -> np.ndarray:
    result=frame.copy();h,w=result.shape[:2];overlay=result.copy()
    # Keep the cube and fingertips unobscured in the final proof frame.
    cv2.rectangle(overlay,(w//2-250,h-112),(w//2+250,h-38),(15,115,35),-1)
    cv2.addWeighted(overlay,.82,result,.18,0,result)
    cv2.putText(result,"STRICT SUCCESS  < 3 deg",(w//2-208,h-66),
        cv2.FONT_HERSHEY_DUPLEX,.86,(255,255,255),2,cv2.LINE_AA)
    return result


def main() -> int:
    a=parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    from stable_baselines3 import PPO
    model=PPO.load(a.model)
    if a.episode_index is None:
        probe=BimanualCubeSimulation(a.seed);a.episode_index=-1
        for index in range(a.search_episodes):
            if run_without_render(probe,model,a.residual_scale):a.episode_index=index;break
        if a.episode_index<0:raise RuntimeError(f"no strict success in {a.search_episodes} episodes")
        print(f"selected_episode_index={a.episode_index}")
    sim=BimanualCubeSimulation(a.seed)
    for _ in range(a.episode_index):run_without_render(sim,model,a.residual_scale)
    _,reset_info=sim.reset(None,"easy")

    sim.model.vis.global_.offwidth=max(sim.model.vis.global_.offwidth,a.width)
    sim.model.vis.global_.offheight=max(sim.model.vis.global_.offheight,a.height)
    renderer=mujoco.Renderer(sim.model,height=a.height,width=a.width)
    camera=mujoco.mj_name2id(sim.model,mujoco.mjtObj.mjOBJ_CAMERA,"camera_environment")
    writer=cv2.VideoWriter(str(a.output),cv2.VideoWriter_fourcc(*"mp4v"),a.fps,(a.width,a.height))
    if not writer.isOpened():raise RuntimeError("OpenCV could not open MP4 writer")

    def render(info,title=False):
        renderer.update_scene(sim.data,camera=camera)
        return annotate(renderer.render(),sim,info,title)

    initial_info={**reset_info,"top_colour":reset_info["initial_top_colour"]}
    first=render(initial_info,True)
    for _ in range(a.fps):writer.write(first)

    accumulator=0.;done=False;info=initial_info;last=first
    while not done:
        _,_,terminated,truncated,info=sim.step(command(sim,model,a.residual_scale));done=terminated or truncated
        accumulator+=a.fps*sim.control_dt
        if accumulator>=1:
            last=render(info);writer.write(last);accumulator-=1

    if not info["success"]:
        writer.release();renderer.close()
        raise RuntimeError(f"selected replay did not succeed: {info['termination_reason']}")
    last=add_success_banner(render(info))
    for _ in range(2*a.fps):writer.write(last)
    writer.release();renderer.close()
    print(f"video={a.output.resolve()}")
    print(f"target={info['target_colour']} top={info['top_colour']} elapsed={sim.elapsed:.2f}s")
    print(f"alignment={sim.target_alignment:.6f} other_visibility={info['other_face_visibility']:.6f}")
    return 0


if __name__=="__main__":raise SystemExit(main())
