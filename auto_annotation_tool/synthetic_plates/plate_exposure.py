"""Constant plate-plane velocity during one global shutter exposure."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


def travel(p):
    # A metre per second is a millimetre per millisecond.
    distance = p.motion_kmh*p.motion_ms/3.6
    theta = math.radians(p.motion_direction)
    return distance*np.float64([math.cos(theta),math.sin(theta)])


def projected_motion(p, dimensions, source_size, matrix, sampling):
    # Project the two ends of the trajectory at plate centre through the
    # actual camera homography, including the final crop scale and rotation.
    motion = travel(p)*np.asarray(source_size)/dimensions
    centre = (np.asarray(source_size)-1.)*.5
    ends = np.array([centre-.5*motion,centre+.5*motion])
    projected = cv2.perspectiveTransform(ends[None],np.asarray(matrix,'d'))[0]
    return Exposure(tuple((projected[1]-projected[0])*sampling))


def observer_motion(p, width_mm, view):
    x,y = travel(p)/width_mm
    a = np.asarray(view.project((x,-y,0.)))
    return Exposure(tuple(a-np.asarray(view.center)))


@dataclass(frozen=True)
class Exposure:
    delta: tuple

    def __post_init__(self):
        # Integrate short paths directly; factor a long box exposure into
        # shorter translated halves. The temporary kernel never scales with
        # an arbitrarily large zoom or physical displacement.
        length = max(map(abs,self.delta))
        folds = max(0,math.ceil(math.log2(max(1.,length/30.))))
        step = np.asarray(self.delta)/(2**folds)
        step[abs(step)<1.e-7] = 0.
        count = max(3, 2*math.ceil(3*max(map(abs,step)))+1)
        radius = np.ceil(abs(step)*.5).astype('i')
        width,height = 2*radius+1
        kernel = np.zeros((height,width),'f')
        # Midpoint quadrature with bilinear spatial sampling. No translation
        # of the midpoint, including for even-length paths and negative angles.
        xy = ((np.arange(count)+.5)/count-.5)[:,None]*step + radius
        x,y = np.floor(xy).astype('i').T
        a,b = (xy-np.floor(xy)).T
        for i,kx in enumerate((1.-a,a)):
            for j,ky in enumerate((1.-b,b)):
                np.add.at(kernel,(np.minimum(height-1,y+j), np.minimum(width-1,x+i)),kx*ky)
        object.__setattr__(self,"kernel",kernel/kernel.sum())
        object.__setattr__(self,"offsets",[step*(.5*2**i) for i in range(folds)])

    def _combine(self,image,maximum):
        h,w = image.shape[:2]
        for x,y in self.offsets:
            def translated(direction):
                return cv2.warpAffine(image,np.float32([[1,0,direction*x],[0,1,direction*y]]),
                                      (w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            a,b = translated(-1),translated(1)
            image = cv2.max(a,b) if maximum else cv2.addWeighted(a,.5,b,.5,0.)
        return image

    def integrate(self,image,background):
        if self.kernel.size==1 and not self.offsets:
            return image
        constant = np.square(np.asarray(background,'f'))
        linear = cv2.multiply(image,image,dtype=cv2.CV_32F)-constant
        field = cv2.filter2D(linear,-1,self.kernel,borderType=cv2.BORDER_CONSTANT)
        linear = self._combine(field,False)+constant
        return cv2.convertScaleAbs(cv2.sqrt(np.maximum(0.,linear)))

    def support(self,mask):
        # A mask denotes occupancy at any instant, not mean brightness.
        # Swept boxes and optical visibility use the identical trajectory.
        kernel = (self.kernel>0.).astype('uint8')
        return self._combine(cv2.dilate(mask,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0),True)
