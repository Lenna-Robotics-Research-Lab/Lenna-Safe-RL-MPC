"""Isolated relaxed discrete-time barrier SQP; no unconditional safety guarantee."""
from copy import deepcopy
import numpy as np
from .refined_predictive_base import UnifiedMPCQP

class PredictiveBarrierMPC(UnifiedMPCQP):
    def configure(self, prediction_dt):
        self.execution_dt=self.robot.dt
        self.robot=deepcopy(self.robot)
        self.robot.dt=float(prediction_dt)
        self.decay_rate=1.0 # per second, fixed across prediction time steps
        self.iteration_time_budget=float('inf')

    def _values(self, states, obstacles):
        if not self.use_hocbf:
            return np.empty(0), []
        # Normalization makes the relaxation dimensionless.
        values=[]; grads=[]
        beta=np.exp(-self.decay_rate*self.robot.dt)
        for k in range(self.config.horizon):
            for i in self._active_barriers:
                o=obstacles[i]; R=self.robot.radius+o.radius+self.cbf.safety_margin
                r0=states[k,:2]-o.predicted_position(k*self.robot.dt)
                r1=states[k+1,:2]-o.predicted_position((k+1)*self.robot.dt)
                values.append((r1@r1/R**2-1)-beta*(r0@r0/R**2-1))
                grads.append((k,2*r1/R**2,-beta*2*r0/R**2))
        return np.array(values),grads

    def _assessment(self, states, controls, slacks, goal, obstacles):
        ng=len(states)
        cost,violation,geo=self._geometric_assessment(states,controls,slacks[:ng],goal,obstacles)
        vals,_=self._values(states,obstacles)
        bs=slacks[ng:] if len(slacks)>ng else np.zeros(len(vals))
        violation=max(violation,float(np.max(-vals-bs,initial=0)),float(np.max(-bs,initial=0)))
        cost+=self.config.obstacle_slack_weight*float(bs@bs)
        return cost,violation,np.r_[geo,np.maximum(-vals,0)]

    def _build_qp(self,states,controls,sensitivities,subgoal,obstacles):
        P,q,A,lo,hi,_=self._geometric_qp(states,controls,sensitivities,subgoal,obstacles)
        vals,grads=self._values(states,obstacles);n=len(vals);old=len(q);dim=old+n;d=2*self.config.horizon
        P=np.pad(P,((0,n),(0,n)));P[old:,old:]=np.eye(n)*(2*self.config.obstacle_slack_weight+self.config.qp_regularization)
        q=np.pad(q,(0,n));A=np.pad(A,((0,0),(0,n)))
        rows=np.zeros((2*n,dim))
        for j,(k,g1,g0) in enumerate(grads):
            rows[j,:d]=g1@sensitivities[k+1][:2]+g0@sensitivities[k][:2]
            rows[j,old+j]=1;rows[n+j,old+j]=1
        return P,q,np.vstack([A,rows]),np.r_[lo,-vals,np.zeros(n)],np.r_[hi,np.full(2*n,np.inf)],states

    def _current_hocbf_residual(self,state,control,obstacles):
        # Compatibility field now contains DISCRETE barrier residual, not HOCBF.
        vals,_=self._values(self._rollout(state,np.tile(control,(self.config.horizon,1))),obstacles)
        return float(np.min(vals[:len(self._active_barriers)],initial=np.inf))

    def _minimum_actual_hocbf(self,states,controls,obstacles):
        return float(np.min(self._values(states,obstacles)[0],initial=np.inf))

    def _accept(self,controls):
        # Shift by actual elapsed execution time, not a whole prediction interval.
        f=self.execution_dt/self.robot.dt
        self.previous_controls=(1-f)*controls+f*np.vstack([controls[1:],controls[-1:]])

    def _emergency_stop(self,state):
        return np.clip(-np.asarray(state)[3:5]/self.execution_dt,
            [self.robot.acceleration_min,self.robot.angular_acceleration_min],
            [self.robot.acceleration_max,self.robot.angular_acceleration_max])

    def set_workspace_bounds(self, world_bounds):
        bounds=np.asarray(world_bounds,dtype=float)
        if bounds.shape!=(4,) or not np.all(np.isfinite(bounds)):
            raise ValueError('Expected finite xmin,xmax,ymin,ymax')
        # Keep the entire disk inside the workspace, with 5mm numerical buffer.
        margin=self.robot.radius+0.005
        self.workspace_lower=bounds[[0,2]]+margin
        self.workspace_upper=bounds[[1,3]]-margin
        if np.any(self.workspace_lower>=self.workspace_upper):
            raise ValueError('Workspace too small for robot footprint')

    def _geometric_qp(self,states,controls,sensitivities,subgoal,obstacles):
        P,q,A,lo,hi,rollout=super()._geometric_qp(states,controls,sensitivities,subgoal,obstacles)
        if not hasattr(self,'workspace_lower'):
            return P,q,A,lo,hi,rollout
        rows=[];lower=[];upper=[]
        for k in range(1,len(states)):
            for axis in range(2):
                row=np.zeros(len(q));row[:2*self.config.horizon]=sensitivities[k][axis]
                rows.append(row)
                lower.append(self.workspace_lower[axis]-states[k,axis])
                upper.append(self.workspace_upper[axis]-states[k,axis])
        # No slack on workspace rows.
        return P,q,np.vstack([A,rows]),np.r_[lo,lower],np.r_[hi,upper],rollout

    def _geometric_assessment(self,states,controls,slacks,goal,obstacles):
        value,violation,required=super()._geometric_assessment(states,controls,slacks,goal,obstacles)
        if hasattr(self,'workspace_lower'):
            from safe_rl_mpc.dynamics import rk4_step
            points=list(states[:,:2])
            # Check intermediate nonlinear samples as well as prediction nodes.
            for k,u in enumerate(controls):
                x=states[k].copy()
                for _ in range(4):
                    x=rk4_step(x,u,self.robot.dt/4,None)
                    points.append(x[:2].copy())
            points=np.asarray(points)
            violation=max(violation,float(np.max(self.workspace_lower-points)),
                          float(np.max(points-self.workspace_upper)))
        return value,violation,required
