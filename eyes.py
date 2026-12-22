"""Run python eyes.py. R replays, Esc closes."""
import time
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parent
photo = cv.imread(str(root / 'eyes.png'), 0)
if photo is None:
    raise SystemExit("Keep eyes.png beside eyes.py")
cv.setNumThreads(2)
try:
    font = ImageFont.truetype('consolab.ttf',10)
except OSError:
    font = ImageFont.load_default(size=10)
def glyph(ch):
    tile = Image.new('L',(6,8))
    ImageDraw.Draw(tile).text((0,-2),ch,font=font,fill=255)
    return np.array(tile)
chars = sorted(map(glyph,' .:-=+ivxuzsotn8A%WM#@'), key=np.sum)
atlas = np.stack([np.clip(chars[int((v/255)**.8*(len(chars)-1))].astype(float)
                          * (v/255)**.55 * 1.55,0,255) for v in range(256)]).astype('uint8')

duration=16.5
W,H=1080,1920
Y,X=np.mgrid[-27:27,-87:87].astype('f')+.5
rng=np.random.default_rng(42)
def rand():
    return rng.random(X.shape,dtype='f')
# Gather particles gradually from left to right into ASCII eyes
x_norm=(X+87.0)/174.0
delay=.1+x_norm*5.8+rand()*.95
part_dur=1.35+rand()*.45
drift_x=-240.0-rand()*380.0
drift_y=(rand()-.5)*560.0
swirl_a=(rand()-.5)*2.0
swirl_r=30.0+rand()*80.0
def ease(x):
    u=np.clip(x,0,1)
    return u*u*(3-2*u)

def frame(t):
    out=np.zeros((H,W),np.uint8)
    # Left-to-right assembly builds the eyes gradually; then they blink.
    arrived=ease((t-delay)/part_dur)
    remaining=1-arrived
    beat=ease((t-8.4)/.6)
    size=2.07-.08*beat-.04*ease((t-11.5)/4)
    size=float(size)
    u=X*size
    v=Y*size*4/3-11
    x=223+.986*u+.168*v
    y=189-.168*u+.986*v
    base=cv.remap(photo,x,y,cv.INTER_LINEAR).astype('f')
    blink=max(ease((t-b)/.15)*(1-ease((t-b-.20)/.24)) for b in [9.4,12.3,14.9])
    for center in [-102,102]:
        d=(u-center)/57
        shape=np.maximum(0,1-d*d)
        line=4+16*shape
        lid=line-42*shape*(1-blink)
        mask=ease((lid-v+5)/6)*ease((v+39)/14)*ease(shape*6)
        skin=cv.remap(photo,x,y-47,cv.INTER_LINEAR)
        base=base*(1-mask*blink)+skin*mask*blink*.84
        base*=1-.95*blink*np.exp(-((v-lid)/4)**2)*ease(shape*8)
    value=np.clip((base-10)*1.20*arrived,0,255).astype('uint8')
    box=cv.addWeighted(atlas[value].reshape(-1,48),.82,np.repeat(value.flatten()[:,None],48,axis=1),.32,0).reshape(54,174,8,6).transpose(0,2,1,3).reshape(432,1044)
    out[744:1176,18:1062]=box
    border_p=float(ease((t-6.6)/1.7))
    span=int(1051*border_p)
    bc=int(185*border_p)
    if span>0:
        cv.line(out,(14,740),(14+span,740),bc,2)
        cv.line(out,(14,1179),(14+span,1179),bc,2)
        cv.line(out,(14,740),(14,1179),bc,2)
    if border_p>.9:
        cv.line(out,(1065,740),(1065,1179),int(185*(border_p-.9)/.1),2)
    if t<9.2:
        travel=remaining*remaining
        a=swirl_a*remaining*1.6
        px=(540+6*X+drift_x*travel+swirl_r*np.sin(a)*remaining).astype(int)
        py=(960+8*Y+drift_y*travel+swirl_r*np.cos(a)*remaining).astype(int)
        active=(t>=delay-.45)&(remaining>.015)
        visible=active&(px>1)&(px<W-2)&(py>1)&(py<H-2)
        sparks=np.zeros_like(out)
        fade_in=ease((t-(delay-.45))/.55)
        sparks[py[visible],px[visible]]=np.clip((base+70)*fade_in*ease(remaining*3),0,255)[visible]
        out=cv.max(out,cv.dilate(sparks,np.ones((2,2),np.uint8)))
    return out

def play():
    name='2 AM'
    cv.namedWindow(name,cv.WINDOW_NORMAL)
    cv.resizeWindow(name,432,768)
    cv.imshow(name,frame(0))
    cv.waitKey(50)
    try:
        while True:

            start=time.perf_counter()
            while True:
                t=min(duration,time.perf_counter()-start)
                cv.imshow(name,cv.resize(frame(t),(432,768),interpolation=cv.INTER_AREA))
                k=cv.waitKey(15)&255
                if k in (27,113) or cv.getWindowProperty(name,cv.WND_PROP_VISIBLE)<1:return
                if k in (114,82):break
    finally:

        cv.destroyAllWindows()
if __name__=='__main__':
    play()


