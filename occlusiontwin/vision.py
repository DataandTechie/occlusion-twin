"""RGB-only localization, four-anchor rectification and held-out verification."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage
from .geometry import homography,project,polygon_area
from .world import PALETTE,ANCHORS

@dataclass
class Perception:
    calibrated:bool
    reason:str
    measurements:dict
    check_error:float|None
    H:np.ndarray|None=None
    pixels:dict|None=None

COLORS=list(PALETTE)
CHROMA=np.asarray([PALETTE[k] for k in COLORS],float)
CHROMA/=CHROMA.sum(axis=1,keepdims=True)

def detect(rgb):
    """Nearest chromaticity within a threshold; largest connected color region."""
    a=np.asarray(rgb,dtype=np.float32)
    if a.ndim!=3 or a.shape[2]!=3:raise ValueError("expected RGB image")
    mask=(a.max(axis=2)-a.min(axis=2))>48
    yy,xx=np.nonzero(mask)
    detections={}
    if not len(xx):return detections
    colors=a[yy,xx];c=colors/np.maximum(colors.sum(axis=1,keepdims=True),1)
    dist=np.linalg.norm(c[:,None,:]-CHROMA[None,:,:],axis=2)
    labels=dist.argmin(axis=1);best=dist.min(axis=1)
    for i,name in enumerate(COLORS):
        keep=(labels==i)&(best<.095)
        if keep.sum()<8:continue
        m=np.zeros(mask.shape,bool);m[yy[keep],xx[keep]]=True
        lab,n=ndimage.label(m)
        sizes=np.bincount(lab.ravel());sizes[0]=0
        if not n or sizes.max()<8:continue
        y,x=np.nonzero(lab==sizes.argmax())
        detections[name]=np.array([x.mean(),y.mean()])
    return detections

def perceive(rgb):
    pix=detect(rgb)
    keys=["nw","ne","se","sw"]
    if not all(k in pix for k in keys):
        return Perception(False,"missing_calibration_anchor",{},None,pixels=pix)
    if "check" not in pix:
        return Perception(False,"missing_heldout_anchor",{},None,pixels=pix)
    p=np.asarray([pix[k] for k in keys]);w=np.asarray([ANCHORS[k] for k in keys])
    if polygon_area(p)<.20*rgb.shape[0]*rgb.shape[1]:
        return Perception(False,"degenerate_anchor_geometry",{},None,pixels=pix)
    try:
        H=homography(p,w)
        error=float(np.linalg.norm(project(H,pix["check"])-ANCHORS["check"]))
        if error>.045:return Perception(False,"heldout_reprojection_error",{},error,pixels=pix)
        measurements={k:project(H,pix[k]) for k in ("robot","obstacle","goal") if k in pix}
        return Perception(True,"verified",measurements,error,H,pix)
    except (ValueError,np.linalg.LinAlgError):
        return Perception(False,"invalid_homography",{},None,pixels=pix)
