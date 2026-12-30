"""Gymnasium adapter with rate-limited 12-axis bimanual commands."""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from .simulation import BimanualCubeSimulation,COLOURS
from .expert import expert_target


class GymBimanualCubeEnv(gym.Env):
    metadata={"render_modes":[]}

    def __init__(self,seed: int=13,target_colour: str|None=None,target_mode: str="easy",max_delta: float=.025,max_residual: float=.12,expert_prior: bool=True,success_tolerance_deg: float=3.0):
        super().__init__();self.core=BimanualCubeSimulation(seed,success_tolerance_deg=success_tolerance_deg);self.target_colour=target_colour
        self.target_mode=target_mode;self.max_delta=max_delta;self.max_residual=max_residual;self.expert_prior=expert_prior;self.command=np.zeros(12,dtype=np.float32)
        self.action_space=gym.spaces.Box(-1,1,shape=(12,),dtype=np.float32)
        self.observation_space=gym.spaces.Box(-10,10,shape=(30,),dtype=np.float32)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if seed is not None:self.core.rng=np.random.default_rng(seed)
        target=self.target_colour
        if options and options.get("target_colour") in COLOURS:target=str(options["target_colour"])
        observation,info=self.core.reset(target,self.target_mode);self.command=self.core.initial_action.astype(np.float32).copy()
        return observation,info

    def step(self,action):
        residual=np.clip(np.asarray(action,np.float32),-1,1)
        centre=expert_target(self.core.elapsed) if self.expert_prior else self.core.initial_action
        desired=np.clip(centre+self.max_residual*residual,0,1)
        self.command=np.clip(self.command+np.clip(desired-self.command,-self.max_delta,self.max_delta),0,1)
        return self.core.step(self.command)
