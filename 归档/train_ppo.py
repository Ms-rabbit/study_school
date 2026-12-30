#!/usr/bin/env python3
"""Train the bimanual state-policy curriculum with PPO + gSDE."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback,EvalCallback
from stable_baselines3.common.env_util import make_vec_env

from bimanual_cube.gym_env import GymBimanualCubeEnv


def main():
    p=argparse.ArgumentParser();p.add_argument("--timesteps",type=int,default=2_000_000)
    p.add_argument("--n-envs",type=int,default=8);p.add_argument("--seed",type=int,default=13)
    p.add_argument("--learning-rate",type=float,default=5e-5)
    p.add_argument("--target-mode",choices=("easy","random"),default="easy")
    p.add_argument("--success-tolerance-deg",type=float,default=3.0,
        help="Curriculum-only success cone; final evaluation must use 3 degrees")
    p.add_argument("--max-residual",type=float,default=.12,
        help="maximum policy correction around the contact trajectory")
    p.add_argument("--resume",type=Path,help="Continue an existing PPO .zip model")
    p.add_argument("--run-dir",type=Path,default=Path("runs/ppo_bimanual"));a=p.parse_args();a.run_dir.mkdir(parents=True,exist_ok=True)
    kwargs={"target_mode":a.target_mode,"success_tolerance_deg":a.success_tolerance_deg,
        "max_residual":a.max_residual}
    env=make_vec_env(GymBimanualCubeEnv,n_envs=a.n_envs,seed=a.seed,env_kwargs=kwargs,monitor_dir=str(a.run_dir/"monitor"),
        monitor_kwargs={"info_keywords":("is_success","termination_reason","target_colour")})
    evaluation=make_vec_env(GymBimanualCubeEnv,n_envs=1,seed=a.seed+10000,env_kwargs=kwargs)
    if a.resume:
        model=PPO.load(a.resume,env=env,tensorboard_log=str(a.run_dir/"tb"))
        model.learning_rate=a.learning_rate
        model.lr_schedule=lambda _progress_remaining:a.learning_rate
    else:
        model=PPO("MlpPolicy",env,learning_rate=a.learning_rate,n_steps=1024,batch_size=1024,n_epochs=4,gamma=.995,
            gae_lambda=.95,clip_range=.2,ent_coef=.001,use_sde=True,sde_sample_freq=25,
            # Begin with modest exploration: large joint noise immediately destroys
            # the physically settled pre-grasp before the policy receives a useful
            # orientation signal.
            policy_kwargs={"net_arch":{"pi":[256,256],"vf":[256,256]},"log_std_init":-2.3},
            tensorboard_log=str(a.run_dir/"tb"),seed=a.seed,verbose=1)
    callbacks=[CheckpointCallback(max(1,100000//a.n_envs),str(a.run_dir/"checkpoints"),"ppo_bimanual"),
        EvalCallback(evaluation,best_model_save_path=str(a.run_dir/"best"),log_path=str(a.run_dir/"eval"),
            eval_freq=max(1,100000//a.n_envs),n_eval_episodes=60)]
    model.learn(a.timesteps,callback=callbacks,progress_bar=True);model.save(a.run_dir/"final_model")
    env.close();evaluation.close();return 0


if __name__=="__main__":raise SystemExit(main())
