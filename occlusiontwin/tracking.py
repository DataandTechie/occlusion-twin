"""Constant-velocity Kalman state with staleness and innovation gating."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Track:
    q:float=.35
    sigma:float=.018
    mean:np.ndarray|None=None
    covariance:np.ndarray|None=None
    age:float=0.
    innovations_rejected:int=0
    def update(self,z,dt):
        if self.mean is None:
            if z is not None:
                self.mean=np.r_[z,0.,0.]
                self.covariance=np.diag([self.sigma**2]*2+[.22**2]*2)
                self.age=0.
            return
        F=np.eye(4);F[0,2]=F[1,3]=dt
        G=np.array([[dt**2/2,0],[0,dt**2/2],[dt,0],[0,dt]])
        self.mean=F@self.mean
        self.covariance=F@self.covariance@F.T+self.q**2*(G@G.T)
        self.age+=dt
        if z is None:return
        H=np.eye(4)[:2];R=np.eye(2)*self.sigma**2
        err=z-H@self.mean;S=H@self.covariance@H.T+R
        # After prolonged dropout prefer re-acquisition over endless gate refusal.
        if float(err@np.linalg.solve(S,err))>16:
            self.innovations_rejected+=1
            if self.age<.7:return
            self.mean=np.r_[z,0.,0.];self.covariance=np.diag([self.sigma**2]*2+[.22**2]*2)
        else:
            K=np.linalg.solve(S,(self.covariance@H.T).T).T
            self.mean+=K@err
            # Joseph form preserves positive-semidefinite covariance numerically.
            I=np.eye(4)-K@H
            self.covariance=I@self.covariance@I.T+K@R@K.T
        self.age=0.
    def future(self,t):
        F=np.array([[1,0,t,0],[0,1,0,t]])
        mean=F@self.mean
        cov=F@self.covariance@F.T+np.eye(2)*(self.q*t*t/2)**2
        sigma=float(np.sqrt(max(np.linalg.eigvalsh(cov)[-1],0.)))
        return mean,sigma
    def summary(self):
        if self.mean is None:return None
        return {"xy":self.mean[:2].tolist(),"velocity":self.mean[2:].tolist(),
                "position_sigma":self.future(0)[1],"age":round(self.age,3),
                "innovation_rejections":self.innovations_rejected}
