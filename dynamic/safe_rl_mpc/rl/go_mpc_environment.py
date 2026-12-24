"""Original GO-MPC neural interface on our frozen randomized navigation plant."""
import numpy as np
from safe_rl_mpc.config import load_config
from safe_rl_mpc.episode_generation import scheduled_episode_config
from safe_rl_mpc.envs.dynamic_navigation import DynamicNavigationEnv
from ..controllers.predictive_barrier import PredictiveBarrierMPC


def encode(plant,obstacles):
    goal=plant.goal-plant.state[:2]; d=float(np.linalg.norm(goal))
    parallel=goal/d if d>1e-8 else goal
    orth=np.array([-parallel[1],parallel[0]])
    heading=(plant.state[2]-np.arctan2(parallel[1],parallel[0])+np.pi)%(2*np.pi)-np.pi
    ego=[d,*goal,plant.robot.radius,heading,plant.robot.v_max]
    # Exactly the original sensor ordering and nearest-nine truncation.
    order=sorted(obstacles,key=lambda o:np.linalg.norm(o.position-plant.state[:2])-o.radius-plant.robot.radius,reverse=True)[-9:]
    rows=np.zeros((9,9),np.float32)
    for j,o in enumerate(order):
        rel=o.position-plant.state[:2];R=o.radius+plant.robot.radius
        rows[j]=[*rel,rel@parallel,rel@orth,o.velocity@parallel,o.velocity@orth,o.radius,R,np.linalg.norm(rel)-R]
    return np.r_[np.asarray(ego,np.float32),rows.ravel()],len(obstacles)*9

class Environment:
    def __init__(self,path,episode,phase='training'):
        cfg, self.scene=scheduled_episode_config(load_config(path),123,phase,episode)
        cfg.environment.optimization_feedback=False
        cfg.environment.qp_failure_penalty=cfg.environment.emergency_stop_penalty=0.
        cfg.environment.max_control_steps=300
        self.cfg=cfg
        self.plant=DynamicNavigationEnv(cfg.robot,cfg.environment,cfg.dynamic_obstacles,cfg.cbf.safety_margin,seed=cfg.seed)
        self.mpc=PredictiveBarrierMPC(cfg.robot,cfg.mpc,cfg.cbf,self.plant.obstacle_count,use_hocbf=False)
        self.mpc.configure(.1);self.mpc.set_workspace_bounds(cfg.environment.world_bounds)
        self.mpc.refinement_iterations=3;self.mpc.hocbf_obstacle_limit=None
        self.plant.reset(seed=self.scene['scene_seed'],randomize=True)
        self.mpc.reset();self.times=[];self.failures=0;self.observation=self.observe()
    def observe(self):
        return encode(self.plant,self.plant.perceived_obstacles())
    def step(self,action):
        a=np.clip(np.asarray(action),-4,4)
        done=False;truncated=False
        for _ in range(2):
            p=self.plant.state[:2]; goal=self.plant.goal
            subgoal=goal.copy() if np.linalg.norm(goal-p)<=4. else p+a
            result=self.mpc.solve(self.plant.state,subgoal,self.plant.perceived_obstacles())
            self.times.append(float(result.solve_time));self.failures+=int(not result.success)
            _,_,terminated,truncated,info=self.plant.step(result.control)
            done=bool(terminated or truncated)
            if done:break
        collision=bool(info['collision']);boundary=bool(info['out_of_bounds'])
        success=bool(info['success']) and not(collision or boundary)
        # Original reward magnitudes and clipping/normalization, once per policy decision.
        if success:reward=3.
        elif collision:reward=-10.
        elif boundary:reward=-.25
        else:
            reward=-.01
            clearance=float(np.min(self.plant.clearances(),initial=np.inf))
            if clearance<=.2:reward+=-.1-clearance/2.
            if truncated:reward+=-10.
        reward=float(np.clip(reward,-10,3)/13.)
        self.observation=self.observe()
        info.update(success=success,collision=collision,out_of_bounds=boundary,timeout=bool(truncated))
        return self.observation,reward,done,info
