"""Color samples indexed by media timestamps, independent of the beat detector."""
from bisect import bisect_right
import numpy as np
import cv2 as cv

def cut_time(a,b):
    # Coarse early recordings only bracket an edit. The midpoint avoids
    # always waiting up to a quarter-second for the next observation.
    return (a+b)*.5 if .135<b-a<.48 else b

def palette(grid):
    # Use local light and chroma to retain saturated highlights on dark sets.
    # Downweight black letterboxing without inventing any colors.
    frame=grid.astype(np.float32)/255.
    mx=frame.max(2)
    w=.12+mx*.65+(mx-frame.min(2))*1.18
    return cv.resize(frame*w[:,:,None],(6,3),interpolation=cv.INTER_AREA)/cv.resize(
        w,(6,3),interpolation=cv.INTER_AREA)[:,:,None]

class FilmColors:
    def __init__(self,times=None,grids=None):
        self.frames=[]
        self.cuts=[]
        self.motion=[]
        if times is not None and grids is not None:
            for t,g in zip(times,grids):self.push(float(t),g)

    def push(self,t,grid):
        col=palette(grid)
        if self.frames:
            prev=self.frames[-1]
            if t<=prev[0]:return
            d=np.abs(col-prev[2])
            cut=(d.mean()>.094 or d.max(axis=2).mean()>.14 or t-prev[0]>.48)
            change=cv.absdiff(grid,prev[1]).mean(axis=2)
            levels=cv.resize(change.astype('f4'),(12,1),interpolation=cv.INTER_AREA)[0]
            self.motion.append(np.minimum(1.,(levels/49.)**.65))
        else:
            cut=False
            self.motion.append(np.zeros(12,'f4'))
        if cut:self.cuts.append(cut_time(prev[0],t))
        # One atomic append for the live reader. Never mutate a published row.
        self.frames.append((t,grid,col,cut))

    def sample(self,t):
        rows=self.frames
        n=len(rows)
        if not n:return None,None
        # Search only the complete prefix while a first play appends more rows.
        j=max(0,bisect_right(rows,t,hi=n,key=lambda row:row[0])-1)
        i=min(n-1,j+1)
        a,raw,col,_=rows[j]
        b,nxt,alt,cut=rows[i]
        if min(abs(a-t),abs(b-t))>.6:return None,None
        if cut and t>=cut_time(a,b):return alt,nxt
        f=0. if cut or j==i else max(0.,min(1.,(t-a)/max(.001,b-a)))
        picture=raw if f==0 else cv.addWeighted(raw,1.-f,nxt,f,0)
        # A symmetric 45 ms Gaussian avoids lag. Never pull light across a cut.
        base=col*(1.-f)+alt*f
        if b-a>.116 or cut:return base,picture
        lo=j
        while lo>0 and not rows[lo][3] and t-rows[lo-1][0]<.11:lo-=1
        hi=j
        while hi+1<n and not rows[hi+1][3] and rows[hi+1][0]-t<.11:hi+=1
        if hi==lo:return base,picture
        chunk=rows[lo:hi+1]
        weights=np.exp(-.5*((np.asarray([r[0] for r in chunk])-t)/.045)**2)
        soft=np.average([r[2] for r in chunk],axis=0,weights=weights)
        return np.float32(.34*base+.66*soft),picture

    def meters(self,t):
        """For the first pass, use actual upcoming motion and edits as cues."""
        i=max(0,bisect_right(self.frames,t,key=lambda row:row[0])-1)
        bands=np.zeros(12,'f4')
        peak=bands.copy()
        for k in range(i,max(-1,i-25),-1):
            age=max(0.,t-self.frames[k][0])
            if age>.7:break
            bands=np.maximum(bands,self.motion[k]-age*2.3)
            peak=np.maximum(peak,self.motion[k]-max(0.,age-.1)*1.16)
        brightness=self.frames[i][2].max(axis=2).mean(axis=0)
        bands=np.maximum(bands,np.repeat(brightness*.36,2))
        energy=float(bands.mean())
        idx=bisect_right(self.cuts,t)
        hit=max(0.,1.-(t-self.cuts[idx-1])/.23) if idx else 0.
        return np.float32([hit,hit*.6,energy,energy,energy,energy,hit,0.,0.]),bands,np.maximum(bands,peak)

def load_colors(path,expected=None):
    with np.load(path,allow_pickle=False) as data:
        dur=float(data['duration'])
        if expected and abs(dur-expected)>.9:raise ValueError('The video length changed. Refresh colors.')
        film=FilmColors(data['ref_time'],data['ref_grid'])
    return film,dur
