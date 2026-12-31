"""Projective calibration without external computer-vision dependencies."""
import numpy as np

def homography(src,dst):
    """Four-point projective solve with h33=1; radians/lengths are not mixed."""
    src,dst=np.asarray(src,float),np.asarray(dst,float)
    if src.shape!=(4,2) or dst.shape!=(4,2): raise ValueError("four 2-D correspondences required")
    a=[];b=[]
    for (x,y),(u,v) in zip(src,dst):
        a += [[x,y,1,0,0,0,-u*x,-u*y],[0,0,0,x,y,1,-v*x,-v*y]]
        b += [u,v]
    try: h=np.linalg.solve(np.asarray(a),np.asarray(b))
    except np.linalg.LinAlgError as e: raise ValueError("degenerate calibration") from e
    return np.r_[h,1.].reshape(3,3)

def project(H,points):
    p=np.asarray(points,float)
    flat=p.reshape(-1,2)
    hp=np.c_[flat,np.ones(len(flat))]@H.T
    if np.any(abs(hp[:,2])<1e-8): raise ValueError("projective point at infinity")
    return (hp[:,:2]/hp[:,2,None]).reshape(p.shape)

def polygon_area(points):
    p=np.asarray(points)
    return .5*abs(float(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1))))
