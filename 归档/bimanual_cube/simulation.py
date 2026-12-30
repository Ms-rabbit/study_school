"""Bimanual, pure-contact cube manipulation simulation."""

from __future__ import annotations

import importlib.util
import itertools
import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .model_builder import OFFICIAL_ROOT, build_model


COLOURS = ("red", "orange", "green", "blue", "white", "yellow")
FACE_NORMALS = np.asarray(((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)), dtype=float)
COLOUR_RGBA = {"red":(1,.05,.04,1),"orange":(.85,.10,.005,1),"green":(.03,.78,.18,1),
    "blue":(.04,.25,1,1),"white":(.95,.95,.95,1),"yellow":(.85,.68,.01,1)}
FINGERS = {"if":1,"mf":2,"rf":3,"lf":4}


def _finger_math():
    path = OFFICIAL_ROOT / "scripts" / "FingerMathURDF.py"
    spec = importlib.util.spec_from_file_location("bimanual_finger_math", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


FINGER_MATH = _finger_math()


def _orientations() -> tuple[np.ndarray, ...]:
    result=[]
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((-1.,1.), repeat=3):
            matrix=np.zeros((3,3))
            for column,row in enumerate(permutation): matrix[row,column]=signs[column]
            if np.linalg.det(matrix)>.5:
                quat=np.empty(4);mujoco.mju_mat2Quat(quat,matrix.reshape(-1));result.append(quat)
    return tuple(result)


CUBE_ORIENTATIONS=_orientations()


@dataclass(frozen=True)
class EpisodeResult:
    target_colour: str
    final_top_colour: str
    success: bool
    best_alignment: float
    max_contacts: int
    termination_reason: str
    primary_impulse_fraction: float
    thumb_index_impulse_ns: float
    ring_little_impulse_ns: float


class BimanualCubeSimulation:
    action_size=12

    def __init__(self, seed: int=13, control_dt: float=.02, success_tolerance_deg: float=3.0) -> None:
        self.model,_=build_model();self.data=mujoco.MjData(self.model);self.rng=np.random.default_rng(seed)
        self.frame_skip=round(control_dt/self.model.opt.timestep);self.control_dt=self.frame_skip*self.model.opt.timestep
        self.time_limit_s=7.;self.elapsed=0.;self.target_index=0;self.stable_time=0.;self.best_alignment=-1.
        self.success_tolerance_deg=float(success_tolerance_deg)
        self.max_contacts=0;self.last_action=np.zeros(12);self.initial_action=np.zeros(12)
        self.initial_pose=np.array([.00,.00,.10,.08,.15,.18,
                                    .00,.00,.10,.08,.15,.18])
        self.primary_impulse_ns=0.0;self.support_impulse_ns=0.0
        self.previous_alignment=0.0
        self.cube_joint_id=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,"colour_cube_joint")
        self.cube_body_id=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,"colour_cube")
        self.cube_geom_id=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,"colour_cube_collision")
        self.indicator_id=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_GEOM,"target_indicator")
        self.actuators={mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_ACTUATOR,i):i for i in range(self.model.nu)}
        self.hand_geoms={i for i in range(self.model.ngeom) if (n:=mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,i)) and (n.endswith("_collision")) and n!="colour_cube_collision"}

    @property
    def qpos_slice(self):
        start=int(self.model.jnt_qposadr[self.cube_joint_id]);return slice(start,start+7)

    @property
    def qvel_slice(self):
        start=int(self.model.jnt_dofadr[self.cube_joint_id]);return slice(start,start+6)

    @property
    def cube_position(self): return self.data.xpos[self.cube_body_id].copy()

    @property
    def cube_velocity(self): return self.data.qvel[self.qvel_slice].copy()

    def world_face_normals(self):
        rotation=np.empty(9);mujoco.mju_quat2Mat(rotation,self.data.qpos[self.qpos_slice][3:7])
        return FACE_NORMALS@rotation.reshape(3,3).T

    def face_scores(self): return self.world_face_normals()[:,2]

    @property
    def target_alignment(self): return float(self.face_scores()[self.target_index])

    @property
    def top_face_index(self): return int(np.argmax(self.face_scores()))

    def contacts(self) -> set[int]:
        found=set()
        for i in range(self.data.ncon):
            c=self.data.contact[i]
            if c.geom1==self.cube_geom_id and c.geom2 in self.hand_geoms:found.add(int(c.geom2))
            elif c.geom2==self.cube_geom_id and c.geom1 in self.hand_geoms:found.add(int(c.geom1))
        return found

    def hand_contact_counts(self) -> tuple[int,int]:
        left=right=0
        for geom in self.contacts():
            name=mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,geom) or ""
            left+=name.startswith("left_");right+=name.startswith("right_")
        return left,right

    def contact_force_profile(self) -> dict[str,float]:
        """Normal contact force per hand/finger, used for control and audit."""
        profile={f"{side}_{finger}":0.0 for side in ("left","right")
                 for finger in ("th","if","mf","rf","lf","palm")}
        wrench=np.zeros(6)
        for index in range(self.data.ncon):
            contact=self.data.contact[index]
            if contact.geom1==self.cube_geom_id:geom=int(contact.geom2)
            elif contact.geom2==self.cube_geom_id:geom=int(contact.geom1)
            else:continue
            if geom not in self.hand_geoms:continue
            name=mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_GEOM,geom) or ""
            key=next((f"{side}_{finger}" for side in ("left","right")
                      for finger in ("th","if","mf","rf","lf","palm")
                      if name.startswith(f"{side}_{finger}_")),None)
            if key is not None:
                mujoco.mj_contactForce(self.model,self.data,index,wrench)
                profile[key]+=abs(float(wrench[0]))
        return profile

    def _targets(self, side: str, action: np.ndarray) -> dict[str,float]:
        a=np.clip(action,0,1);result={f"{side}_th_root_link":1.57*a[0]}
        for index,(finger,finger_id) in enumerate(FINGERS.items(),2):
            pos=.018*float(a[index]);angles=FINGER_MATH.HAND_FingerPosToAngle(finger_id,pos)
            for suffix,value in zip(("slider_link","slider_abpart_link","proximal_link","distal_link","connecting_link"),(pos,*angles),strict=True):
                result[f"{side}_{finger}_{suffix}"]=value
        pos=.010*float(a[1]);angles=FINGER_MATH.HAND_FingerPosToAngle(0,pos)
        for suffix,value in zip(("proximal_link","slider_link","connecting_link","distal_link"),(angles[0],pos,angles[1],angles[2]),strict=True):
            result[f"{side}_th_{suffix}"]=value
        return result

    def apply_action(self, action: np.ndarray) -> None:
        action=np.clip(np.asarray(action,float),0,1)
        if action.shape!=(12,):raise ValueError(action.shape)
        for side,part in (("left",action[:6]),("right",action[6:])):
            for joint,value in self._targets(side,part).items():
                actuator=self.actuators.get(f"act_{joint}")
                if actuator is not None:self.data.ctrl[actuator]=value

    def reset(self, target_colour: str|None=None, target_mode: str="easy"):
        mujoco.mj_resetData(self.model,self.data)
        # Thumb/index-biased opposing pinch with small real-world variation.
        # The cube rests on ring/little fingers; the thumbs press from above.
        # Index and middle fingers start open so they have room to roll it.
        # The mirrored thumb mechanisms need different opposition commands to
        # produce symmetric world-space pressure on the cube.
        # Thumb/index establish the bilateral precision pinch. Ring/little
        # fingers remain underneath as a low-level safety cradle rather than
        # being the main source of rotation torque.
        # Begin the curriculum with small but non-zero calibration error.  The
        # old 0.001 action noise caused a brittle rigid-contact bifurcation;
        # larger actuator uncertainty belongs in later domain randomization.
        left=self.initial_pose[:6]+self.rng.normal(0,.0003,6)
        right=self.initial_pose[6:]+self.rng.normal(0,.0003,6)
        self.initial_action=np.clip(np.r_[left,right],0,1);self.last_action=self.initial_action.copy()
        self.apply_action(self.initial_action)
        self.data.qpos[self.qpos_slice][:3]=(0,0,1.0);self.data.qpos[self.qpos_slice][3:7]=(1,0,0,0)
        mujoco.mj_forward(self.model,self.data)
        for _ in range(round(.25/self.model.opt.timestep)):mujoco.mj_step(self.model,self.data)
        # Rejection sampling belongs strictly to reset: accept only a
        # physically settled pre-grasp with contact from both hands.
        for _attempt in range(24):
            # Millimetre-scale placement error and a few degrees of angular
            # error model a repeatable fixture/hand placement without making
            # every reset identical.
            offset=self.rng.uniform((-.00015,-.00015,-.00015),(.00015,.00015,.00015))
            quaternion=CUBE_ORIENTATIONS[int(self.rng.integers(len(CUBE_ORIENTATIONS)))].copy()
            axis=self.rng.normal(size=3);axis/=np.linalg.norm(axis);angle=self.rng.uniform(-.005,.005)
            perturb=np.r_[math.cos(angle/2),axis*math.sin(angle/2)];combined=np.empty(4)
            mujoco.mju_mulQuat(combined,perturb,quaternion)
            # Precision-pinch workspace: the cube is centred between the
            # opposing thumb/index pairs, not down in the ring/little cradle.
            self.data.qpos[self.qpos_slice][:3]=np.array((-.160,0,.635))+offset
            self.data.qpos[self.qpos_slice][3:7]=combined;self.data.qvel[self.qvel_slice]=0
            mujoco.mj_forward(self.model,self.data)
            for _ in range(round(.15/self.model.opt.timestep)):mujoco.mj_step(self.model,self.data)
            left_contacts,right_contacts=self.hand_contact_counts()
            if left_contacts and right_contacts and self.cube_position[2]>.55:
                break
        top=self.top_face_index
        if target_colour is None:
            if target_mode=="easy":
                # First curriculum primitive: the differential pinch below
                # rolls the face initially pointing along world +X upward.
                self.target_index=int(np.argmax(self.world_face_normals()[:,0]))
            elif target_mode=="random":
                self.target_index=int(self.rng.choice([i for i in range(6) if i!=top]))
            else:
                raise ValueError(f"unknown target mode: {target_mode}")
        else:self.target_index=COLOURS.index(target_colour)
        self.model.geom_rgba[self.indicator_id]=COLOUR_RGBA[COLOURS[self.target_index]]
        self.elapsed=0;self.stable_time=0;self.best_alignment=self.target_alignment;self.previous_alignment=self.target_alignment;self.max_contacts=0
        self.primary_impulse_ns=0.0;self.support_impulse_ns=0.0
        return self.observation(),{"target_colour":COLOURS[self.target_index],"initial_top_colour":COLOURS[top],
            "initial_action":self.initial_action.copy(),"cube_offset_xyz_m":offset}

    def observation(self):
        return np.r_[self.cube_position-np.array((0,0,.60)),self.cube_velocity/np.r_[np.ones(3),np.full(3,10)],
            self.data.qpos[self.qpos_slice][3:7],self.world_face_normals()[self.target_index],self.target_alignment,
            self.last_action,self.elapsed/self.time_limit_s].astype(np.float32)

    def step(self, action: np.ndarray):
        action=np.clip(np.asarray(action,float),0,1);previous_action=self.last_action.copy();self.last_action=action.copy();self.apply_action(action)
        for _ in range(self.frame_skip):mujoco.mj_step(self.model,self.data)
        self.elapsed+=self.control_dt;alignment=self.target_alignment;self.best_alignment=max(self.best_alignment,alignment)
        progress=alignment-self.previous_alignment;self.previous_alignment=alignment
        contacts=self.contacts();left,right=self.hand_contact_counts();self.max_contacts=max(self.max_contacts,len(contacts))
        force_profile=self.contact_force_profile()
        primary_force=sum(v for k,v in force_profile.items() if k.endswith(("_th","_if")))
        support_force=sum(v for k,v in force_profile.items() if k.endswith(("_rf","_lf")))
        self.primary_impulse_ns+=primary_force*self.control_dt
        self.support_impulse_ns+=support_force*self.control_dt
        left_primary=force_profile["left_th"]+force_profile["left_if"]
        right_primary=force_profile["right_th"]+force_profile["right_if"]
        omega=float(np.linalg.norm(self.cube_velocity[3:]));in_workspace=np.linalg.norm(self.cube_position[:2])<.24 and self.cube_position[2]>.30
        other_scores=np.delete(self.face_scores(),self.target_index)
        other_visible=max(0.0,float(np.max(other_scores)))
        # "Full face visible" is represented by a tight 3-degree cone: no
        # neighbouring face may contribute more than sin(3 deg) to the top
        # view. Require three consecutive control frames and bilateral contact;
        # slow residual motion is allowed because the task is reorientation,
        # not a separate long-horizon static-hold task.
        tolerance=math.radians(self.success_tolerance_deg)
        stable=self.top_face_index==self.target_index and alignment>math.cos(tolerance) and other_visible<math.sin(tolerance) and omega<1.0 and left>0 and right>0
        self.stable_time=self.stable_time+self.control_dt if stable else 0
        success=self.stable_time>=.06;dropped=not in_workspace;terminated=success or dropped;truncated=self.elapsed>=self.time_limit_s and not terminated
        reward=40*float(np.clip(progress,-.2,.2))+.25*(alignment-.20)-.20*other_visible
        reward+=.02*min(len(contacts),6)-.01*np.square(action-previous_action).sum()-.02
        # Retain a bilateral cage while rotating and explicitly teach the
        # policy to remove angular energy before it reaches the strict cone.
        reward += .04*float(left>0)+.04*float(right>0)+.01*min(left,right)
        # Contact-force terms are deliberately bounded.  A previous raw-force
        # reward let PPO collect more return by squeezing harder without
        # rotating.  The ratio instead selects *where* the physical wrench is
        # generated: thumb/index should lead, ring/little may only stabilize.
        relevant_force=primary_force+support_force
        primary_fraction=primary_force/max(relevant_force,1e-9)
        if relevant_force>.05:
            reward += .08*primary_fraction-.04*(1-primary_fraction)
        reward += .06*float(left_primary>.05 and right_primary>.05)
        reward -= .035*min(omega,10.0)
        if self.elapsed>.30 and (left==0 or right==0): reward-=.12
        if alignment>.90:reward+=.15
        if alignment>.95:reward+=.35-.10*min(omega,4.0)
        if alignment>.98:
            # The strict task is not merely to pass through the target pose:
            # reward braking there so that the full face remains exposed.
            reward+=.60-.18*min(omega,4.0)
        if success:reward+=500
        if dropped:reward-=100
        reason="target_stable" if success else "dropped" if dropped else "time_limit" if truncated else "running"
        info={"success":success,"is_success":success,"target_colour":COLOURS[self.target_index],"top_colour":COLOURS[self.top_face_index],
            "target_alignment":alignment,"other_face_visibility":other_visible,"left_contacts":left,"right_contacts":right,"contact_count":len(contacts),
            "primary_force_n":primary_force,"support_force_n":support_force,
            "primary_force_fraction":primary_fraction,
            "contact_force_profile_n":force_profile,"success_tolerance_deg":self.success_tolerance_deg,
            "termination_reason":reason,"physics_only":True}
        return self.observation(),float(reward),terminated,truncated,info

    def result(self, reason: str):
        fraction=self.primary_impulse_ns/max(self.primary_impulse_ns+self.support_impulse_ns,1e-9)
        return EpisodeResult(COLOURS[self.target_index],COLOURS[self.top_face_index],self.stable_time>=.06,
            self.best_alignment,self.max_contacts,reason,fraction,self.primary_impulse_ns,self.support_impulse_ns)
