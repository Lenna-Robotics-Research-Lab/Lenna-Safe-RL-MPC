"""Frozen benchmark SQP core: up to three refinements with nonlinear validation."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import List, Sequence, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import LinearConstraint, minimize

from ..config import CBFConfig, MPCConfig, RobotConfig
from ..dynamics import rk4_step, wrap_angle
from ..envs.dynamic_navigation import MotionObstacle

import os
import warnings
from pathlib import Path


@dataclass
class MPCResult:
    control: np.ndarray
    predicted_states: np.ndarray
    objective: float
    success: bool
    backend: str
    solve_time: float
    message: str
    safety_feasible: bool
    max_hocbf_slack: float
    min_hocbf_residual: float
    min_predicted_hocbf_residual: float


def hocbf_terms(
    state: np.ndarray,
    control: np.ndarray,
    obstacle: MotionObstacle,
    center: np.ndarray,
    safe_radius: float,
    gamma1: float,
    gamma2: float,
    obstacle_acceleration_bound: float,
) -> np.ndarray:
    """Return ``[h, psi1, psi2]`` for a squared-distance HOCBF.

    ``psi2`` contains a worst-case line-of-sight obstacle acceleration term.
    The obstacle is otherwise predicted with constant velocity over the MPC
    horizon.  All three nested-set values are constrained by the unified QP.
    """

    x = np.asarray(state, dtype=np.float64)
    u = np.asarray(control, dtype=np.float64)
    relative_position = x[:2] - np.asarray(center, dtype=np.float64)
    heading = np.array([np.cos(x[2]), np.sin(x[2])])
    normal = np.array([-np.sin(x[2]), np.cos(x[2])])
    robot_velocity = x[3] * heading
    relative_velocity = robot_velocity - obstacle.velocity
    robot_acceleration = u[0] * heading + x[3] * x[4] * normal

    h = float(relative_position @ relative_position - safe_radius**2)
    h_dot = float(2.0 * relative_position @ relative_velocity)
    h_ddot = float(
        2.0 * relative_velocity @ relative_velocity
        + 2.0 * relative_position @ robot_acceleration
    )
    if obstacle.dynamic:
        h_ddot -= 2.0 * float(np.linalg.norm(relative_position)) * float(
            obstacle_acceleration_bound
        )
    psi1 = h_dot + gamma1 * h
    psi2 = h_ddot + (gamma1 + gamma2) * h_dot + gamma1 * gamma2 * h
    return np.array([h, psi1, psi2], dtype=np.float64)


class UnifiedMPCQP:
    """Horizon-wide MPC QP, optionally including embedded robust HOCBF rows."""

    def __init__(
        self,
        robot: RobotConfig,
        mpc: MPCConfig,
        cbf: CBFConfig,
        obstacle_count: int,
        use_hocbf: bool,
    ) -> None:
        if mpc.horizon < 10:
            raise ValueError("MPC horizon must be at least 10")
        if obstacle_count < 0:
            raise ValueError("obstacle_count must be non-negative")
        self.robot = robot
        self.config = mpc
        self.cbf = cbf
        self.obstacle_count = int(obstacle_count)
        self.use_hocbf = bool(use_hocbf)
        self.previous_controls = np.zeros((mpc.horizon, 2), dtype=np.float64)
        self.previous_applied = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self.previous_controls.fill(0.0)
        self.previous_applied.fill(0.0)

    def notify_applied_control(self, control) -> None:
        self.previous_applied = np.asarray(control, dtype=np.float64).copy()

    def tracking_control(self, state, subgoal) -> np.ndarray:
        state = np.asarray(state, dtype=np.float64)
        delta = np.asarray(subgoal, dtype=np.float64) - state[:2]
        distance = float(np.linalg.norm(delta))
        desired_heading = np.arctan2(delta[1], delta[0]) if distance > 1.0e-8 else state[2]
        heading_error = float(wrap_angle(desired_heading - state[2]))
        desired_speed = min(self.robot.v_max, distance) * max(0.0, np.cos(heading_error))
        desired_yaw = np.clip(2.2 * heading_error, self.robot.omega_min, self.robot.omega_max)
        return np.clip(
            [2.0 * (desired_speed - state[3]), 3.0 * (desired_yaw - state[4])],
            [self.robot.acceleration_min, self.robot.angular_acceleration_min],
            [self.robot.acceleration_max, self.robot.angular_acceleration_max],
        )

    def solve(self, state, subgoal, obstacles: Sequence[MotionObstacle]) -> MPCResult:
        started = perf_counter()
        x0 = np.asarray(state, dtype=np.float64)
        goal = np.asarray(subgoal, dtype=np.float64)
        count=getattr(self,"hocbf_obstacle_limit",None)
        self._active_barriers=sorted(range(len(obstacles)),key=lambda i: np.linalg.norm(x0[:2]-obstacles[i].position))[:count]
        if len(obstacles) != self.obstacle_count:
            raise ValueError("MPC obstacle count changed after construction")
        try:
            controls, states, slacks, value, backend, message = self._refine(x0, goal, obstacles, started)
            max_slack = float(np.max(slacks[self.config.horizon+1:])) if self.use_hocbf and len(slacks)>self.config.horizon+1 else 0.0
            current_residual = self._current_hocbf_residual(
                states[0], controls[0], obstacles
            )
            predicted_residual = self._minimum_actual_hocbf(
                states, controls, obstacles
            )
            safety_feasible = bool(
                not self.use_hocbf
                or current_residual >= -5.0 * self.config.solver_tolerance
            )
            self._accept(controls)
            return MPCResult(
                control=controls[0].copy(),
                predicted_states=states,
                objective=value,
                success=True,
                backend=backend,
                solve_time=perf_counter() - started,
                message=message,
                safety_feasible=safety_feasible,
                max_hocbf_slack=max_slack,
                min_hocbf_residual=current_residual,
                min_predicted_hocbf_residual=predicted_residual,
            )
        except Exception as error:
            if self.use_hocbf and self.config.cbf_failure_mpc_recovery:
                try:
                    return self._recover_without_cbf(x0, goal, obstacles, started, error)
                except Exception as recovery_error:
                    error = RuntimeError(f"{error}; MPC recovery rejected: {recovery_error}")
            control = self._emergency_stop(x0)
            controls = np.tile(control, (self.config.horizon, 1))
            states = self._rollout(x0, controls)
            return MPCResult(
                control=control,
                predicted_states=states,
                objective=float("inf"),
                success=False,
                backend="emergency_stop",
                solve_time=perf_counter() - started,
                message=str(error),
                safety_feasible=False if self.use_hocbf else True,
                max_hocbf_slack=float("inf") if self.use_hocbf else 0.0,
                min_hocbf_residual=self._current_hocbf_residual(
                    states[0], controls[0], obstacles
                ),
                min_predicted_hocbf_residual=self._minimum_actual_hocbf(
                    states, controls, obstacles
                ),
            )

    def _barrier_slots(self, obstacles):
        return [(k, i, r) for k in range(self.config.horizon)
                for i in self._active_barriers for r in range(3)] if self.use_hocbf else []

    def _assessment(self, states, controls, slacks, goal, obstacles):
        ng = len(states)
        value, violation, required_geo = self._geometric_assessment(
            states, controls, slacks[:ng], goal, obstacles)
        slots = self._barrier_slots(obstacles)
        # Initial call supplies geometric zeros only; initialize barrier slack too.
        bs = slacks[ng:] if len(slacks) > ng else np.zeros(len(slots))
        required = []
        terms = {}
        if self.use_hocbf:
            for k in range(self.config.horizon):
                for i in self._active_barriers:
                    o=obstacles[i]
                    terms[k, i] = hocbf_terms(states[k], controls[k], o,
                        o.predicted_position(k*self.robot.dt),
                        self.robot.radius+o.radius+self.cbf.safety_margin,
                        self.config.cbf_gamma1,self.config.cbf_gamma2,
                        self.cbf.obstacle_acceleration_bound)
        for index, (k,i,r) in enumerate(slots):
            v = terms[k,i][r]
            required.append(max(0., -v))
            violation = max(violation, -v-bs[index], -bs[index])
        value += self.config.obstacle_slack_weight*float(bs@bs)
        return value, violation, np.concatenate([required_geo, required])

    def _build_qp(self, states, controls, sensitivities, subgoal, obstacles):
        P,q,A,lo,hi,_ = self._geometric_qp(states,controls,sensitivities,subgoal,obstacles)
        if not self.use_hocbf:
            return P,q,A,lo,hi,states
        slots=self._barrier_slots(obstacles); old=len(q);dim=old+len(slots)
        P=np.pad(P,((0,len(slots)),(0,len(slots))))
        P[old:,old:]=np.eye(len(slots))*(2*self.config.obstacle_slack_weight+self.config.qp_regularization)
        q=np.pad(q,(0,len(slots)));A=np.pad(A,((0,0),(0,len(slots))))
        rows=[];lower=[];upper=[];index={slot:old+j for j,slot in enumerate(slots)}
        d=2*self.config.horizon
        for k in range(self.config.horizon):
            for i in self._active_barriers:
                o=obstacles[i]
                v,gx,gu=self._linearize_hocbf(states[k],controls[k],o,
                    o.predicted_position(k*self.robot.dt),
                    self.robot.radius+o.radius+self.cbf.safety_margin)
                mapping=gx@sensitivities[k];mapping[:,2*k:2*k+2]+=gu
                for r in range(3):
                    row=np.zeros(dim);row[:d]=mapping[r]
                    row[index[k,i,r]]=1.
                    rows.append(row);lower.append(-v[r]);upper.append(np.inf)
        for j in range(old,dim):
            row=np.zeros(dim);row[j]=1;rows.append(row);lower.append(0.);upper.append(np.inf)
        return P,q,np.vstack([A,np.asarray(rows).reshape(-1,dim)]),np.r_[lo,lower],np.r_[hi,upper],states

    def _geometric_assessment(self, states, controls, slacks, goal, obstacles):
        selected=obstacles
        margins=[];required=np.zeros(len(states))
        for k,x in enumerate(states):
            for o in selected:
                e=x[:2]-o.predicted_position(k*self.robot.dt)
                raw=float(e@e/(self.robot.radius+o.radius+.05)**2-1)
                required[k]=max(required[k],-raw)
                margins.append(raw+slacks[k])
        bound=max(float(np.max(np.abs(controls)-3)),float(np.max(-states[:,3])),float(np.max(states[:,3]-1.1)),float(np.max(np.abs(states[:,4])-2)),float(np.max(np.abs(states[:,2])-1.5*np.pi)),float(np.max(np.abs(states[:,:2])-50)),float(np.max(-slacks)),0.)
        violation=max(bound,-min(margins,default=0))
        e=states[-1,:2]-goal;r=np.linalg.norm(e)
        value=8*float(e@e)/max(r,1)+float(np.sum(.005*controls[:,0]**2/10+.005*controls[:,1]**2/12))+10000*float(slacks@slacks)
        return value,violation,required

    def _refine(self, x0, goal, obstacles, started):
        controls=self._reference_controls(x0,goal);states=self._rollout(x0,controls)
        slacks=self._assessment(states,controls,np.zeros(len(states)),goal,obstacles)[2]
        limit=getattr(self,'refinement_iterations',3);history=[];best=None;message='';backend='osqp'
        for iteration in range(limit):
            if iteration and perf_counter()-started>=getattr(self, "iteration_time_budget", .08):break
            sensitivity=self._condensed_sensitivities(states,controls)
            problem=self._build_qp(states,controls,sensitivity,goal,obstacles)
            try:solution,backend,message=self._solve_qp(*problem[:5])
            except Exception:
                if best is not None:break
                raise
            du=solution[:2*self.config.horizon].reshape(-1,2)
            target_slacks=solution[2*self.config.horizon:]
            oldvalue,oldviol,_=self._assessment(states,controls,slacks,goal,obstacles)
            accepted=None
            for alpha in [1.,.5,.25,.125,.0625,.03125]:
                uc=controls+alpha*du;xc=self._rollout(x0,uc);sc=(1-alpha)*slacks+alpha*target_slacks
                # Slacks are auxiliary variables: minimize them exactly for the nonlinear candidate.
                sc=self._assessment(xc,uc,sc,goal,obstacles)[2]
                val,viol,_=self._assessment(xc,uc,sc,goal,obstacles)
                if viol<=.002 and val+1e6*viol<=oldvalue+1e6*oldviol+1e-7:
                    accepted=(uc,xc,sc,val);break
            history.append(dict(iteration=iteration,accepted=accepted is not None,alpha=alpha,violation=float(viol),objective=float(val)))
            if accepted is None:break
            controls,states,slacks,val=accepted;best=(controls.copy(),states.copy(),slacks.copy(),val)
            if np.max(np.abs(alpha*du))<1e-3:break
        if not hasattr(self,'refinement_records'):self.refinement_records=[]
        self.refinement_records.append(history)
        if best is None:raise RuntimeError('No nonlinear-validated descent step')
        controls,states,slacks,val=best
        return controls,states,slacks,val,backend,'nonlinear validated; '+message

    def _recover_without_cbf(self, state, goal, obstacles, started, original_error):
        # A separate builder preserves normal CBF mode for the next sample.
        builder = UnifiedMPCQP(self.robot, self.config, self.cbf,
                               self.obstacle_count, use_hocbf=False)
        builder.previous_controls = self.previous_controls.copy()
        builder.previous_applied = self.previous_applied.copy()
        reference = builder._reference_controls(state, goal)
        states = builder._rollout(state, reference)
        sensitivities = builder._condensed_sensitivities(states, reference)
        problem = builder._build_qp(states, reference, sensitivities, goal, obstacles)
        solution, backend, message = builder._solve_qp(*problem[:5])
        controls = reference + solution[:2 * self.config.horizon].reshape(-1, 2)
        self._validate_recovery(state, controls, obstacles)
        states = self._rollout(state, controls)
        self._accept(controls)
        return MPCResult(
            control=controls[0].copy(), predicted_states=states,
            objective=float(.5 * solution @ problem[0] @ solution + problem[1] @ solution),
            # Preserve original QP failure for counters and RL feedback.
            success=False, backend="mpc_recovery_" + backend,
            solve_time=perf_counter() - started,
            message=f"CBF QP failed: {original_error}; validated MPC recovery: {message}",
            safety_feasible=False, max_hocbf_slack=float("inf"),
            min_hocbf_residual=self._current_hocbf_residual(state, controls[0], obstacles),
            min_predicted_hocbf_residual=self._minimum_actual_hocbf(states, controls, obstacles),
        )

    def _validate_recovery(self, state, controls, obstacles):
        robot = self.robot
        if not np.all(np.isfinite(controls)):
            raise ValueError("nonfinite control")
        lower = np.array([robot.acceleration_min, robot.angular_acceleration_min])
        upper = np.array([robot.acceleration_max, robot.angular_acceleration_max])
        tolerance = 10 * self.config.solver_tolerance
        if np.any(controls < lower - tolerance) or np.any(controls > upper + tolerance):
            raise ValueError("actuator limits")
        x = np.asarray(state).copy()
        # Screen intermediate samples too; this is not a robust safety proof.
        for k, u in enumerate(controls):
            for j in range(5):
                x = rk4_step(x, u, robot.dt / 5, None)
                if (not np.all(np.isfinite(x)) or
                    x[3] < robot.v_min - tolerance or x[3] > robot.v_max + tolerance or
                    x[4] < robot.omega_min - tolerance or x[4] > robot.omega_max + tolerance):
                    raise ValueError("nonlinear state limits")
                t = (k + (j + 1) / 5) * robot.dt
                for obstacle in obstacles:
                    clearance = np.linalg.norm(x[:2] - obstacle.predicted_position(t))
                    if clearance < robot.radius + obstacle.radius + .001:
                        raise ValueError("nonlinear obstacle clearance")

    def _reference_controls(self, state: np.ndarray, subgoal: np.ndarray) -> np.ndarray:
        controls = self.previous_controls.copy()
        if np.linalg.norm(controls) < 1.0e-8:
            predicted = state.copy()
            for k in range(self.config.horizon):
                controls[k] = self.tracking_control(predicted, subgoal)
                predicted = rk4_step(predicted, controls[k], self.robot.dt, None)
        return controls

    def _rollout(self, state: np.ndarray, controls: np.ndarray) -> np.ndarray:
        states = np.empty((self.config.horizon + 1, 5), dtype=np.float64)
        states[0] = state
        for k, control in enumerate(controls):
            states[k + 1] = rk4_step(states[k], control, self.robot.dt, None)
        return states

    def _linearize_dynamics(self, state: np.ndarray, control: np.ndarray):
        state_epsilon = 1.0e-5
        control_epsilon = 1.0e-5
        a_matrix = np.empty((5, 5), dtype=np.float64)
        b_matrix = np.empty((5, 2), dtype=np.float64)
        for index in range(5):
            perturbation = np.zeros(5)
            perturbation[index] = state_epsilon
            plus = rk4_step(state + perturbation, control, self.robot.dt, None)
            minus = rk4_step(state - perturbation, control, self.robot.dt, None)
            a_matrix[:, index] = (plus - minus) / (2.0 * state_epsilon)
        for index in range(2):
            perturbation = np.zeros(2)
            perturbation[index] = control_epsilon
            plus = rk4_step(state, control + perturbation, self.robot.dt, None)
            minus = rk4_step(state, control - perturbation, self.robot.dt, None)
            b_matrix[:, index] = (plus - minus) / (2.0 * control_epsilon)
        return a_matrix, b_matrix

    def _condensed_sensitivities(self, states, controls) -> List[np.ndarray]:
        control_dimension = 2 * self.config.horizon
        sensitivities = [np.zeros((5, control_dimension), dtype=np.float64)]
        for k in range(self.config.horizon):
            a_matrix, b_matrix = self._linearize_dynamics(states[k], controls[k])
            next_sensitivity = a_matrix @ sensitivities[-1]
            next_sensitivity[:, 2 * k : 2 * k + 2] += b_matrix
            sensitivities.append(next_sensitivity)
        return sensitivities

    @staticmethod
    def _add_quadratic(p_matrix, q_vector, mapping, offset, weight):
        p_matrix[: mapping.shape[1], : mapping.shape[1]] += 2.0 * mapping.T @ weight @ mapping
        q_vector[: mapping.shape[1]] += 2.0 * mapping.T @ weight @ offset

    def _geometric_qp(self, states, controls, sensitivities, subgoal, obstacles):
        # Isolated SQP approximation of the released GO-MPC mathematical problem.
        # N=19 transitions gives the 20 state stages used by FORCES x01..x20.
        n = self.config.horizon
        d = 2*n
        dim = d+n+1
        P = np.eye(dim)*self.config.qp_regularization
        q = np.zeros(dim)
        for k in range(n):
            S = np.zeros((2,d)); S[:,2*k:2*k+2]=np.eye(2)
            self._add_quadratic(P,q,S,controls[k],np.diag([0.005/10,0.005/12]))
        # Exact gradient and PSD Hessian away from the distance=1 kink.
        e = states[-1,:2]-subgoal
        r = np.linalg.norm(e)
        if r <= 1:
            grad=16*e; H=16*np.eye(2)
        else:
            grad=8*e/r; H=8*(np.eye(2)/r-np.outer(e,e)/r**3)
        S=sensitivities[-1][:2]
        P[:d,:d]+=S.T@H@S
        q[:d]+=S.T@grad
        P[d:,d:]+=20000*np.eye(n+1)
        rows=[]; lo=[]; hi=[]
        def add(c,l=-np.inf,u=np.inf,slack=None):
            row=np.zeros(dim);row[:d]=c
            if slack is not None:row[d+slack]=1
            rows.append(row);lo.append(l);hi.append(u)
        for k in range(n):
            for j in range(2):
                c=np.zeros(d);c[2*k+j]=1
                add(c,-3-controls[k,j],3-controls[k,j])
        for k in range(n+1):
            for j,l,u in [(0,-50,50),(1,-50,50),(2,-1.5*np.pi,1.5*np.pi),(3,0,1.1),(4,-2,2)]:
                add(sensitivities[k][j],l-states[k,j],u-states[k,j])
            # Select nearest six by current distance, without reproducing upstream indexing bugs.
            selected=obstacles
            for o in selected:
                e=states[k,:2]-o.predicted_position(k*self.robot.dt)
                R=self.robot.radius+o.radius+0.05
                add(2*e@sensitivities[k][:2]/R**2,1-e@e/R**2,slack=k)
            add(np.zeros(d),0,slack=k)
        return P,q,np.asarray(rows),np.asarray(lo),np.asarray(hi),states

    def _linearize_hocbf(self, state, control, obstacle, center, radius):
        x=np.asarray(state);u=np.asarray(control);r=x[:2]-center
        e=np.array([np.cos(x[2]),np.sin(x[2])]);n=np.array([-e[1],e[0]])
        v=x[3];omega=x[4];a=u[0];w=v*e-obstacle.velocity
        ar=a*e+v*omega*n;g1=self.config.cbf_gamma1;g2=self.config.cbf_gamma2
        gs=g1+g2;gp=g1*g2
        values=hocbf_terms(x,u,obstacle,center,radius,g1,g2,self.cbf.obstacle_acceleration_bound)
        gx=np.zeros((3,5));gu=np.zeros((3,2))
        gx[0,:2]=2*r
        gx[1,:2]=2*w+2*g1*r;gx[1,2]=2*r@(v*n);gx[1,3]=2*r@e
        gx[2,:2]=2*ar+2*gs*w+2*gp*r
        norm=np.linalg.norm(r)
        if obstacle.dynamic and norm>1e-12:
            gx[2,:2]-=2*self.cbf.obstacle_acceleration_bound*r/norm
        gx[2,2]=4*v*(w@n)+2*r@(a*n-v*omega*e)+2*gs*r@(v*n)
        gx[2,3]=4*w@e+2*r@(omega*n)+2*gs*r@e
        gx[2,4]=2*r@(v*n);gu[2,0]=2*r@e
        return values,gx,gu

    def _solve_qp(self, p_matrix, q_vector, matrix, lower, upper):
        requested = self.config.backend.lower()
        if requested not in {"auto", "osqp", "scipy"}:
            raise ValueError("unified QP backend must be auto, osqp, or scipy")
        if requested == "auto":
            # SciPy is the dependency fallback when OSQP is unavailable. Do
            # not launch a second, potentially long nonlinear optimizer after
            # OSQP has already diagnosed this particular QP as infeasible.
            try:
                import osqp  # noqa: F401

                backends = ["osqp"]
            except ImportError:
                backends = ["scipy"]
        else:
            backends = [requested]
        messages = []
        for backend in backends:
            try:
                if backend == "osqp":
                    import osqp

                    solver = osqp.OSQP()
                    solver.setup(
                        P=sparse.csc_matrix(p_matrix),
                        q=q_vector,
                        A=sparse.csc_matrix(matrix),
                        l=lower,
                        u=upper,
                        verbose=False,
                        polishing=True,
                        eps_abs=self.config.solver_tolerance,
                        eps_rel=1.0e-7,
                        max_iter=self.config.max_iterations,
                    )
                    # result = solver.solve()
                    # if result.x is None or result.info.status_val not in (1, 2):
                    #     raise RuntimeError(result.info.status)
                    result = solver.solve()

                    failed = (
                        result.x is None
                        or result.info.status_val not in (1, 2)
                    )

                    # Diagnostic only: enabled through an environment variable.
                    dump_name = os.environ.get("MPC_QP_DUMP")

                    if failed and dump_name:
                        dump_path = Path(dump_name)

                        # Preserve the first failure, not the later deadlock.
                        if not dump_path.exists():
                            try:
                                dump_path.parent.mkdir(
                                    parents=True, exist_ok=True
                                )

                                def dense(value):
                                    if sparse.issparse(value):
                                        return value.toarray()
                                    return np.asarray(value)

                                np.savez_compressed(
                                    dump_path,
                                    P=dense(p_matrix),
                                    q=np.asarray(q_vector),
                                    A=dense(matrix),
                                    lower=np.asarray(lower),
                                    upper=np.asarray(upper),
                                    eps_abs=self.config.solver_tolerance,
                                    eps_rel=1.0e-7,
                                    max_iter=self.config.max_iterations,
                                    status=str(result.info.status),
                                    status_val=int(result.info.status_val),
                                    iterations=int(result.info.iter),
                                    primal_residual=float(
                                        result.info.prim_res
                                    ),
                                    dual_residual=float(
                                        result.info.dual_res
                                    ),
                                    run_time_s=float(result.info.run_time),
                                    x=(
                                        np.asarray(result.x)
                                        if result.x is not None
                                        else np.empty(0)
                                    ),
                                    osqp_version=str(osqp.__version__),
                                    numpy_version=str(np.__version__),
                                )
                                print(
                                    f"Saved first failed QP: {dump_path}",
                                    flush=True,
                                )
                            except Exception as dump_error:
                                warnings.warn(
                                    f"Could not save QP diagnostic: "
                                    f"{dump_error}"
                                )

                    if failed:
                        raise RuntimeError(result.info.status)
                    candidate = np.asarray(result.x, dtype=np.float64)
                    message = str(result.info.status)
                else:
                    objective = lambda value: 0.5 * value @ p_matrix @ value + q_vector @ value
                    gradient = lambda value: p_matrix @ value + q_vector
                    result = minimize(
                        objective,
                        np.zeros(len(q_vector)),
                        jac=gradient,
                        method="SLSQP",
                        constraints=[LinearConstraint(matrix, lower, upper)],
                        options={
                            "ftol": self.config.solver_tolerance,
                            "maxiter": min(self.config.max_iterations, 500),
                            "disp": False,
                        },
                    )
                    if not result.success:
                        raise RuntimeError(result.message)
                    candidate = np.asarray(result.x, dtype=np.float64)
                    message = str(result.message)
                value = matrix @ candidate
                violation = max(
                    float(np.max(np.maximum(lower - value, 0.0))),
                    float(np.max(np.maximum(value - upper, 0.0))),
                )
                if violation > 10.0 * self.config.solver_tolerance:
                    raise RuntimeError("maximum QP violation {:.3e}".format(violation))
                return candidate, backend, message
            except Exception as error:
                messages.append("{}: {}".format(backend, error))
        raise RuntimeError("; ".join(messages))

    def _minimum_actual_hocbf(self, states, controls, obstacles) -> float:
        if not self.use_hocbf or not obstacles:
            return float("inf")
        values = []
        for k in range(self.config.horizon):
            for obstacle in obstacles:
                center = obstacle.predicted_position(k * self.robot.dt)
                radius = self.robot.radius + obstacle.radius + self.cbf.safety_margin
                values.extend(
                    hocbf_terms(
                        states[k],
                        controls[k],
                        obstacle,
                        center,
                        radius,
                        self.config.cbf_gamma1,
                        self.config.cbf_gamma2,
                        self.cbf.obstacle_acceleration_bound,
                    )
                )
        return float(np.min(values))

    def _current_hocbf_residual(self, state, control, obstacles) -> float:
        if not self.use_hocbf or not obstacles:
            return float("inf")
        values = []
        for obstacle in obstacles:
            radius = self.robot.radius + obstacle.radius + self.cbf.safety_margin
            values.extend(
                hocbf_terms(
                    state,
                    control,
                    obstacle,
                    obstacle.position,
                    radius,
                    self.config.cbf_gamma1,
                    self.config.cbf_gamma2,
                    self.cbf.obstacle_acceleration_bound,
                )
            )
        return float(np.min(values))

    def _emergency_stop(self, state) -> np.ndarray:
        return np.array(
            [
                np.clip(
                    -state[3] / self.robot.dt,
                    self.robot.acceleration_min,
                    self.robot.acceleration_max,
                ),
                np.clip(
                    -state[4] / self.robot.dt,
                    self.robot.angular_acceleration_min,
                    self.robot.angular_acceleration_max,
                ),
            ]
        )

    def _accept(self, controls) -> None:
        self.previous_controls = np.vstack([controls[1:], controls[-1:]])
