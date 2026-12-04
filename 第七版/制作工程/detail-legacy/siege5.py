"""Fictional changes of territorial control at Moscow in the June campaign."""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt,gaussian_filter
from PIL import Image,ImageDraw

import map_v3 as atlas
import moscow_v31 as urban

START,CLOSED,INNER,CENTRE,CLEAR,END=130.,138.,143.,154.,164.,177.
CX,CY=atlas.CITY_POS['moscow']
UCX,UCY=np.rint(urban.pixels(urban.CITY_POINT)).astype(int)
UW,UH=urban.WIDTH,urban.HEIGHT
SLICE=np.s_[CY-89:CY+94,CX-98:CX+146]
LY,LX=np.indices((183,244),dtype='float32')
GX,GY=LX-98,LY-89
SX=CX-98
SY=CY-89

def _ease(t,a,b):
    u=np.clip((float(t)-a)/(b-a),0.,1.)
    return u*u*(3-2*u)

@lru_cache(maxsize=1)
def street_print():
    return np.asarray(Image.open(Path(__file__).parent/'map-data'/'moscow-1974-street-ink.png').convert('L'))

@lru_cache(maxsize=1)
def city_plates():
    ink=street_print()
    west,east,_=urban.layers()
    # Incised streets from the period sheet remain readable on both territory fills.
    line=(np.power(ink.astype('float32')/255,.67)*.65)[:,:,None]
    # Rivers retain the pale-blue outlines of the original registered geography.
    water=(west[:,:,2].astype('int16')-west[:,:,0].astype('int16')>28)
    line[water]=0
    def tinted(src,col):
        return np.rint(src*(1-line)+np.array(col)*line).astype('uint8')
    return tinted(west,(133,151,147)),tinted(east,(184,131,117))

@lru_cache(maxsize=1)
def urban_times():
    """A city-wide arrival-time surface; street-bounded blocks share part of their timing."""
    yy,xx=np.indices((UH,UW),dtype='float32')
    # The outer closed perimeter follows a deformed ellipse; the western strip remains open
    # until both views report closure. District fronts then shrink into separate pockets.
    wx=xx+5*np.sin(yy/19)+4*np.sin((yy+xx)/34)
    wy=yy+5*np.sin(xx/29)+3*np.sin((yy-xx)/25)
    rr=np.sqrt(((wx-201)/161)**2+((wy-139)/99)**2)
    times=143.+(1.-rr)*25.
    # A flat central area keeps the encircled city largely intact while the suburbs change.
    times=np.minimum(times,145.15+1.1*np.sin(yy/48)*np.cos(xx/35))
    # Western, central and two outlying city groups, each with its own end time.
    for x,y,rx,ry,late in ((90,157,82,64,164.),(UCX,UCY,77,59,154.),
                             (266,89,56,44,150.2),(312,191,48,42,147.3),
                             (160,68,44,46,149.5)):
        r=np.sqrt(((wx-x)/rx)**2+((wy-y)/ry)**2)
        times=np.maximum(times,late-r*12.6)
    # Form connected street blocks from the project's transcribed city plan, including both
    # river channels. Block medians temper the smooth field so neighbours change separately.
    roads=cv2.morphologyEx((street_print()>25).astype('uint8')*255,cv2.MORPH_CLOSE,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    for k,_,path in urban.layers()[2]:
        if k in ('ring','avenue','street_ink','water','landmark'):
            cv2.polylines(roads,[path],k=='landmark',255,1,cv2.LINE_8,4)
    n,labels,stats,_=cv2.connectedComponentsWithStats((roads==0).astype('uint8'),connectivity=4)
    usable=(labels!=0)&(stats[labels,cv2.CC_STAT_AREA]>14)
    near=distance_transform_edt(~usable,return_distances=False,return_indices=True)
    cells=labels[tuple(near)]
    # Larger blocks contain several neighbourhoods rather than taking a single date.
    snap=np.minimum(.84,1100/(stats[:,cv2.CC_STAT_AREA]+420.))
    means=np.bincount(cells.ravel(),weights=times.ravel(),minlength=n)
    counts=np.bincount(cells.ravel(),minlength=n)
    means/=np.maximum(counts,1)
    times=times*(1-snap[cells])+means[cells]*snap[cells]
    times=gaussian_filter(times,.62).astype('float32')
    # Two control-point times describe the centre and final western remnant respectively.
    # Monotonic remapping preserves the urban shapes while locking the film's exact results.
    centre=float(times[UCY,UCX]);peak=float(times.max())
    times=np.interp(times,[times.min(),138.,143.,centre,peak],[130.3,138.,143.,154.,164.]).astype('float32')
    times[UCY,UCX]=154.
    petal=np.sqrt(((wx-201)/163.)**2+((wy-136)/107.)**2)
    ceiling=np.interp(petal,[.76,.84,.91,.97,1.03,1.09,1.14,1.25,1.45,1.7],
                      [165.,162.,156.,148.,142.,138.6,137.3,135.3,132.3,130.3])
    times=np.minimum(times,ceiling).astype('float32')
    # Western-edge connection to the area outside the enclosed centre (same topology at both scales).
    corridor=np.maximum(0,1-np.abs(yy-(143.+4*np.sin(xx/31)))/22)
    corridor=np.where(xx<UCX,corridor,0)
    times=np.maximum(times,130.+8*corridor**.8)
    spine=(np.abs(yy-(143.+4*np.sin(xx/31)))<=1.1)&(xx<UCX)
    times[spine]=np.maximum(times[spine],138.)
    return times

def city_field(t):
    """Boolean urban control, true where the Soviet side is shown."""
    return urban_times()<=t

@lru_cache(maxsize=1)
def _theater_times():
    # A generalised city defences symbol, pegged to the same office location and district
    # control dates. Its footprint is ~39x31 km on the theater sheet.
    mx=(UCX+GX*12.0).astype('float32')
    my=(UCY+GY*11.3).astype('float32')
    vals=cv2.remap(urban_times(),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0.)
    vals[89,98]=154.
    # Preserve a tiny legible western city group until the capitulation report.
    vals[89+1,98-9]=164.
    return vals

def theater_control(t,old_t,base=None):
    """Full theater mask including the besieged urban patch; no changes to the public atlas."""
    if base is None:base=atlas.control_mask(old_t)
    if not START<=t<END:return base
    out=base.copy()
    seg=out[SLICE]
    ref=base[SLICE]
    starts=np.argmax(ref!=0,axis=1).astype('float32')
    # The westward bulge joins the exterior front. Its edges blend into the original front
    # beyond the north and south suburbs. Once the normal front passes the bulge it disappears.
    target=98-38+(GY[:,0]/44)**2*66+3*np.sin(GY[:,0]/8.)
    ramp=_ease(t,START,CLOSED)
    bound=starts-ramp*np.maximum(0,starts-target)
    expanded=LX>=bound[:,None]
    expanded|=(ref!=0)
    # Early contact initially covers only the advancing eastern edge.
    # The central German area has a visible approach to the west until the encirclement date.
    residual=_theater_times()>t
    if t<CLOSED:
        w=1.35+14.5*(1-ramp)
        spine=(abs(GY-(1.0+2*np.sin(GX/13.)))<=w)&(GX<=1)&(GX>=-61)
        residual=residual|spine
    seg[:]=np.where(expanded&~residual,255,0)
    return out

def render_siege_map(t,old_t,markers=()):
    if not START<=t<END:return atlas.render_map(old_t,markers,t)
    scene,base,_=atlas._paint_mosaic(old_t)
    mask=theater_control(t,old_t,base)
    grey,red,clip,gain_red,gain_blue,_,dark_front,front,*_=atlas._base_layers()
    rmask=mask[SLICE]
    local_clip=clip[SLICE]
    patch=grey[SLICE].copy()
    cv2.copyTo(red[SLICE],cv2.bitwise_and(rmask,local_clip),patch)
    prior_t=atlas._delta_reference(old_t)
    if prior_t is not None:
        prior=atlas._key_mask(prior_t)[SLICE]
        changed=cv2.bitwise_and(cv2.bitwise_xor(rmask,prior),local_clip)
        cv2.copyTo(gain_red[SLICE],cv2.bitwise_and(changed,rmask),patch)
        cv2.copyTo(gain_blue[SLICE],cv2.bitwise_and(changed,cv2.bitwise_not(rmask)),patch)
    for color,k in ((dark_front,atlas.KERNEL2),(front,atlas.KERNEL1)):
        edge=cv2.morphologyEx(mask,cv2.MORPH_GRADIENT,k)
        cv2.copyTo(color[SLICE],cv2.bitwise_and(edge[SLICE],local_clip),patch)
    im=Image.fromarray(scene)
    im.paste(Image.fromarray(patch),(SX,SY))
    labs,alpha=atlas._fixed_label_overlay(old_t<179)
    im.paste(labs,(0,0),alpha)
    atlas._write_nodes(im,old_t,mask,active=markers,pulse_time=t)
    return im

def render_siege_detail(t,size=(408,270)):
    west,east=city_plates()
    turns=urban_times()
    # Continuous antialiasing across the control contour retains movement between frame times.
    mix=np.clip((t-turns)/.07+.5,0,1)
    state=np.rint(west+(east.astype('float32')-west)*mix[:,:,None]).astype('uint8')
    g=(turns>t).astype('uint8')*255
    # A padded exterior prevents the frame itself from becoming a line on the map.
    border=cv2.copyMakeBorder(g,2,2,2,2,cv2.BORDER_REPLICATE)
    edges=cv2.morphologyEx(border,cv2.MORPH_GRADIENT,atlas.KERNEL1)[2:-2,2:-2]
    mask=cv2.GaussianBlur(edges,(3,3),.72)
    opacity=mask.astype('float32')[:,:,None]/255*.89
    state=np.rint(state*(1-opacity)+np.array([229,153,115])*opacity).astype('uint8')
    im=Image.fromarray(state).convert('RGBA')
    im.alpha_composite(urban.lettering())
    d=ImageDraw.Draw(im)
    ink=(22,29,31); dot=atlas.RED if t>=154 else atlas.BLUE
    d.ellipse((UCX-4,UCY-4,UCX+4,UCY+4),fill=ink,outline=dot,width=2)
    d.point((UCX,UCY),fill=(240,223,177))
    im=im.convert('RGB')
    return im if size==(UW,UH) else im.resize(size,Image.Resampling.LANCZOS)
