"""Planar physical simulator and deterministic moving-obstacle scenarios."""
from dataclasses import dataclass
import numpy as np
from PIL import Image, ImageDraw
from .geometry import homography, project

SIZE=np.array([3.0,2.0])
PALETTE={
    "nw":(240,225,32), "ne":(24,220,224), "se":(161,58,224),
    "sw":(242,133,28), "check":(239,57,160),
    "robot":(42,95,239), "obstacle":(240,43,39), "goal":(38,223,76)
}
ANCHORS={"nw":(.12,.12),"ne":(2.88,.12),"se":(2.88,1.88),"sw":(.12,1.88),"check":(.13,1.)}

@dataclass(frozen=True)
class Config:
    dt:float=.10
    speed:float=.65
    accel:float=1.7
    robot_radius:float=.115
    obstacle_radius:float=.155
    goal_radius:float=.12
    max_steps:int=120

def clip_length(v,maximum):
    v=np.asarray(v,dtype=float)
    norm=np.linalg.norm(v,axis=-1,keepdims=True)
    return v*np.minimum(1,maximum/np.maximum(norm,1e-12))

def integrate(position,velocity,command,cfg=Config()):
    """One semi-implicit time step; supports vectorized planner rollouts."""
    command=clip_length(command,cfg.speed)
    new_v=clip_length(velocity+clip_length(command-velocity,cfg.accel*cfg.dt),cfg.speed)
    return position+new_v*cfg.dt,new_v

class World:
    def __init__(self,seed,scenario,cfg=Config()):
        if scenario not in ("crossing","blind_crossing","camera_dropout","turning"):
            raise ValueError("unknown scenario")
        self.cfg=cfg; self.scenario=scenario; self.rng=np.random.default_rng(seed)
        self.robot=np.array([.35,1.+self.rng.uniform(-.045,.045)])
        self.velocity=np.zeros(2);self.goal=np.array([2.65,1.+self.rng.uniform(-.045,.045)])
        self.ox=1.46+self.rng.uniform(-.12,.12);self.oy=.22+self.rng.uniform(0,.12)
        self.ov=self.rng.uniform(.29,.42); self.t=0.;self.collided=False;self.reached=False
        self.phase=self.rng.uniform(0,6.28);self.min_clearance=np.inf; self.path_length=0.
    def obstacle(self,t=None):
        t=self.t if t is None else t
        if self.scenario=="turning":
            return np.array([self.ox+.18*np.sin(1.1*t), .25+1.35*(.5-.5*np.cos(1.03*t))])
        y=self.oy+self.ov*t
        # Reflect at the physical workspace limit.
        a=(y-.20)%3.2
        y=.20+(a if a<=1.6 else 3.2-a)
        return np.array([self.ox,y])
    def visibility(self):
        hidden=self.scenario in ("blind_crossing","camera_dropout") and 1.2<=self.t<=3.1
        badcam=self.scenario=="camera_dropout" and 3.5<=self.t<=4.1
        if self.scenario=="turning": hidden=2.0<=self.t<=2.7
        return not hidden,not badcam
    def render(self):
        """Render *only* RGB pixels. No simulator state leaks through metadata."""
        phase=self.phase+self.t*.55
        jitter=np.array([6*np.sin(phase),4*np.cos(phase*.91)])
        corners=np.array([[12,13],[307,18],[301,226],[17,220]],dtype=float)+jitter
        corners+=np.array([[2*np.cos(phase),2],[-3,2*np.sin(phase)],[3*np.sin(phase),-2],[1,-2*np.cos(phase)]])
        H=homography(np.array([[0,0],[3,0],[3,2],[0,2]]),corners)
        im=Image.new("RGB",(320,240),(30,35,41));d=ImageDraw.Draw(im)
        def polygon(points,color,outline=None):
            d.polygon([tuple(x) for x in project(H,np.asarray(points))],fill=color,outline=outline)
        polygon([[0,0],[3,0],[3,2],[0,2]],(75,81,86))
        for x in np.arange(0.0,3.01,.25):
            d.line([tuple(p) for p in project(H,[[x,0],[x,2]])],fill=(83,90,95),width=1)
        for y in np.arange(0.0,2.01,.25):
            d.line([tuple(p) for p in project(H,[[0,y],[3,y]])],fill=(83,90,95),width=1)
        theta=np.linspace(0,2*np.pi,28,endpoint=False)
        circle=np.stack([np.cos(theta),np.sin(theta)],axis=-1)
        def disk(pos,r,color,outline=None):
            polygon(np.asarray(pos)+r*circle,color,outline)
        obs_visible,calib_visible=self.visibility()
        for key,xy in ANCHORS.items():
            if key=="check" and not calib_visible:continue
            disk(xy,.047,PALETTE[key])
        disk(self.goal,.09,PALETTE["goal"])
        if obs_visible: disk(self.obstacle(),self.cfg.obstacle_radius,PALETTE["obstacle"],(255,167,120))
        else:
            # Synthetic optical dropout: a neutral camera overlay completely masks the obstacle marker.
            xy=self.obstacle()
            polygon([xy+[-.18,-.18],xy+[.18,-.18],xy+[.18,.18],xy+[-.18,.18]],(107,112,116))
        disk(self.robot,self.cfg.robot_radius,PALETTE["robot"],(151,193,255))
        factors=np.array([1.+.035*np.sin(phase),1.+.025*np.cos(phase),1.-.03*np.sin(phase)])
        rgb=np.asarray(im).astype(float)*factors*(.84+.14*np.sin(phase*.71))+self.rng.normal(0,1.8,(240,320,3))
        return np.uint8(np.clip(rgb,0,255))
    def step(self,command):
        before=self.robot.copy();obs0=self.obstacle()
        nxt,v=integrate(self.robot,self.velocity,command,self.cfg)
        # World wall is physical; violating it counts as a failure.
        walls=np.minimum(nxt,SIZE-nxt)
        wall_clear=float(np.min(walls)-self.cfg.robot_radius)
        obs1=self.obstacle(self.t+self.cfg.dt)
        # Continuous swept closest approach within this integration step.
        a=before-obs0;b=(nxt-before)-(obs1-obs0)
        f=np.clip(-float(a@b)/max(float(b@b),1e-12),0,1)
        clearance=float(np.linalg.norm(a+f*b)-self.cfg.robot_radius-self.cfg.obstacle_radius)
        self.min_clearance=min(self.min_clearance,clearance,wall_clear)
        if min(clearance,wall_clear)<0:self.collided=True
        self.robot=nxt;self.velocity=v;self.t+=self.cfg.dt
        self.path_length+=float(np.linalg.norm(nxt-before))
        self.reached=bool(np.linalg.norm(self.robot-self.goal)<=self.cfg.goal_radius and np.linalg.norm(v)<.18)
