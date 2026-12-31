"""Candidate-control MPC with explicit perception health and an uncertainty margin."""
from dataclasses import dataclass
import numpy as np
from .tracking import Track
from .world import Config,SIZE,clip_length,integrate

@dataclass
class Plan:
    cmd:np.ndarray
    state:str
    rejected:int=0
    candidates:int=0
    clearance:float|None=None

class Controller:
    def __init__(self,mode="belief",config=Config()):
        if mode not in ("direct","point","belief"):raise ValueError("unknown mode")
        self.mode=mode;self.cfg=config
        self.robot=Track(q=1.5,sigma=.014)
        self.obstacle=Track(q=.31,sigma=.016)
        self.goal=Track(q=.02,sigma=.014)
        self.last=np.zeros(2)

    def decide(self,perception):
        cfg=self.cfg
        ms=perception.measurements
        for key,track in [("robot",self.robot),("obstacle",self.obstacle),("goal",self.goal)]:
            track.update(ms.get(key),cfg.dt)
        def hold(state,rejected=0,total=0):
            self.last=np.zeros(2)
            return Plan(self.last.copy(),state,rejected,total)
        if self.robot.mean is None or self.goal.mean is None:return hold("uninitialized")
        if self.mode=="belief":
            if not perception.calibrated:return hold("calibration_hold")
            if self.robot.age>.20 or self.goal.age>.25:return hold("localization_hold")
            if self.obstacle.mean is None or self.obstacle.age>.8:return hold("occlusion_hold")
        p=self.robot.mean[:2];v=clip_length(self.robot.mean[2:],cfg.speed)
        g=self.goal.mean[:2];delta=g-p;distance=float(np.linalg.norm(delta))
        direct=clip_length(delta*1.8,cfg.speed)
        if distance<cfg.goal_radius*.65:return hold("goal_braking")
        if self.mode=="direct":
            self.last=direct;return Plan(direct,"direct")
        angles=np.linspace(-np.pi,np.pi,25,endpoint=False)+np.arctan2(delta[1],delta[0])
        directions=np.c_[np.cos(angles),np.sin(angles)]
        commands=np.vstack([directions*s for s in [cfg.speed,.42,.20]]+[direct[None,:],np.zeros((1,2))])
        n=len(commands);pts=np.tile(p,(n,1));vel=np.tile(v,(n,1))
        admissible=np.ones(n,bool);minclear=np.full(n,10.);near_clear=np.full(n,10.);near_wall=np.full(n,10.)
        # 1.2s constant-command rollout, evaluated every perception frame.
        horizon=12
        for j in range(1,horizon+1):
            pts,vel=integrate(pts,vel,commands,cfg)
            wall=np.min(np.minimum(pts,SIZE-pts),axis=1)-cfg.robot_radius
            admissible&=wall>.025
            minclear=np.minimum(minclear,wall)
            if j<=4:near_wall=np.minimum(near_wall,wall);near_clear=np.minimum(near_clear,wall)
            if self.obstacle.mean is not None:
                op,os=self.obstacle.future(j*cfg.dt)
                robot_sigma=self.robot.future(j*cfg.dt)[1]
                # Heuristic uncertainty inflation; deliberately not called a formal chance bound.
                margin=.045
                if self.mode=="belief":margin+=min(.28,1.7*np.hypot(os,robot_sigma*.32))
                centers=[op]
                if self.mode=="belief":
                    # Near a wall, linear extrapolation is not physically plausible.
                    # Retain stop-at-wall and reflected-motion alternatives.
                    lo=cfg.obstacle_radius+.035;hi=SIZE-lo
                    clipped=np.clip(op,lo,hi)
                    reflected=np.where(op<lo,2*lo-op,np.where(op>hi,2*hi-op,op))
                    if not np.allclose(clipped,op):centers=[clipped,np.clip(reflected,lo,hi)]
                clearance=np.min([np.linalg.norm(pts-c,axis=1) for c in centers],axis=0)-cfg.robot_radius-cfg.obstacle_radius-margin
                admissible&=clearance>0
                minclear=np.minimum(minclear,clearance)
                if j<=4:near_clear=np.minimum(near_clear,clearance)
        rejected=int((~admissible).sum())
        if not admissible.any():
            # Zero velocity is not necessarily safe when an obstacle is moving.
            # Select the least-bad short-horizon escape only if it improves
            # predicted near-term clearance over braking.
            if self.mode=="belief":
                safe_wall=near_wall>.015
                score=near_clear-.02*np.linalg.norm(commands,axis=1)
                score[~safe_wall]=-np.inf
                idx=int(np.argmax(score));brake=n-1
                if score[idx]>near_clear[brake]+.015:
                    self.last=commands[idx].copy()
                    return Plan(self.last,"contingency_escape",rejected,n,float(near_clear[idx]))
            return hold("no_admissible_rollout",rejected,n)
        # Terminal goal progress, near-obstacle penalty and maneuver smoothness.
        score=np.linalg.norm(pts-g,axis=1)+.035*np.linalg.norm(commands-self.last,axis=1)
        score+=.10*np.exp(-np.maximum(minclear,0)/.14)+.015*(cfg.speed-np.linalg.norm(commands,axis=1))
        score[~admissible]=np.inf
        idx=int(score.argmin());self.last=commands[idx]
        return Plan(self.last.copy(),"mpc",rejected,n,float(minclear[idx]))
    def status(self):
        return {"robot":self.robot.summary(),"obstacle":self.obstacle.summary(),"goal":self.goal.summary()}
