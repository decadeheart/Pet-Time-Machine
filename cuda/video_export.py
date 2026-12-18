"""Portrait dance edits. All animals come from generated video frames."""
from functools import lru_cache
from io import BytesIO
from fractions import Fraction
from .video_music import soundtrack
from .video_timeline import FPS, MAX_MP4_BYTES, frame_count, timeline
import json
import math
from pathlib import Path
import secrets
import av
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

W,H=540,960

@lru_cache(maxsize=1)
def badge():
    # Match the actual glyph height to the short side, independent of font metrics.
    for name in ('/mnt/c/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'):
        if Path(name).is_file():
            font=ImageFont.truetype(name,64)
            break
    else:
        raise RuntimeError('Chinese font required for the AI video label')
    text='AI 生成'
    l,t,r,b=font.getbbox(text)
    height=math.ceil(W*.05)+1
    mask=Image.new('L',(r-l,b-t))
    ImageDraw.Draw(mask).text((-l,-t),text,font=font,fill=255)
    mask=mask.crop(mask.getbbox())
    mask=mask.resize((round(height*mask.width/mask.height),height),Image.Resampling.LANCZOS)
    # A fine white outline keeps the grey text legible on moving fur.
    alpha=np.pad(np.asarray(mask),2)
    coverage=cv2.dilate(alpha,np.ones((5,5),np.uint8))
    label=Image.new('RGBA',(alpha.shape[1],alpha.shape[0]),'white')
    label.paste('#696969',(0,0,label.width,label.height),Image.fromarray(alpha))
    label.putalpha(Image.fromarray(coverage))
    return label

def ease(x):
    f=max(0,min(1,x))
    return f*f*(3-2*f)

@lru_cache(maxsize=3)
def border_distance(h,w):
    row,col=np.ogrid[:h,:w]
    dist=np.minimum(np.minimum(row,h-1-row),np.minimum(col,w-1-col))
    return np.clip(dist.astype(np.float32)/32,0,1)


def on_stage(canvas,source,x,y,width,angle=0):
    # Only the outside of the seamless backdrop is transparent. Flood fill
    # from the edge so white patches surrounded by fur stay opaque.
    h,w=source.shape[:2]
    matte=(np.min(source,axis=2)<233).astype(np.uint8)
    matte=cv2.morphologyEx(matte,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    edge=cv2.copyMakeBorder(matte,1,1,1,1,cv2.BORDER_CONSTANT,value=0)
    cv2.floodFill(edge,None,(0,0),2)
    exterior=(edge[1:-1,1:-1]==2)
    alpha=np.where(exterior,np.clip((253-np.min(source,axis=2).astype(np.float32))/20,0,1),1)
    # Fade out low-contrast shadows that meet the crop, without fading paws.
    # A light grey studio can extend to the edge of the generated image.
    # Taper its perimeter smoothly, never paste a visible rectangular matte.
    if min(h,w)>72:
        dist=border_distance(h,w)
        light=np.clip((np.min(source,axis=2).astype(np.float32)-197)/30,0,1)
        alpha*=1-(1-dist)*light
    margin=min(16,h//6)
    if margin:
        fade=np.linspace(0,1,margin,dtype=np.float32)[:,None]
        alpha[-margin:]*=np.where(np.min(source[-margin:],axis=2)<185,1,fade[::-1])
    alpha=cv2.GaussianBlur(alpha,(5,5),0)
    # Bound the affine placement to the visible part of this dancer.
    matrix=cv2.getRotationMatrix2D((w/2,h/2),angle,width/w)
    matrix[:,2]+=(x-w/2,y-h/2)
    dx,dy=(np.abs(matrix[:,:2])@np.array([w,h]))*.5+1
    left,top=max(0,int(x-dx)),max(0,int(y-dy))
    right,bottom=min(W,math.ceil(x+dx)),min(H,math.ceil(y+dy))
    if right<=left or bottom<=top:return
    matrix[:,2]-=(left,top)
    dest=canvas[top:bottom,left:right]
    size=(right-left,bottom-top)
    cut=cv2.warpAffine(source,matrix,size,borderValue=(255,255,255))
    a=cv2.warpAffine(alpha,matrix,size)[:,:,None]
    dest[:]=cut*a+dest*(1-a)

def studio_colour(frames):
    # A single background per clip avoids flashing borders when a paw moves.
    sample=frames[0]
    corners=np.concatenate((sample[:18,:20],sample[:18,-20:]),axis=1)
    rgb=np.median(corners,axis=(0,1))
    return tuple(int(v) for v in rgb) if rgb.min()>=222 else (255,255,255)


def compose(frames,i,shot,background):
    t=i/FPS
    if shot.close:
        # Cut on the beat. This is a separately generated approach, not a
        # magnification of the original still. Fill the 9:16 viewport.
        source=frames[i]
        h,w=source.shape[:2]
        scale=max(H/h,W/w)
        canvas=cv2.resize(source,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_CUBIC)
        left=(canvas.shape[1]-W)//2
        canvas=canvas[:H,left:left+W]
    else:
        canvas=np.full((H,W,3),background,dtype=np.uint8)
        count=shot.length
        k=i
        beat=(shot.start+i)/FPS*144/60
        pulse=.5+.5*math.cos(2*math.pi*beat)
        source=frames[k]
        width=554+32*ease((t-(count/FPS-.48))/.45)
        on_stage(canvas,source,W/2,478,width)
        # Four offset performances enter on successive eighth-note accents.
        # Keep the centre free for the main dancer's face and paws.
        for j,(x,y,angle,delay) in enumerate(((40,901,-21,5),(508,32,158,10),
                                              (503,906,22,14),(39,20,201,7))):
            entry=(1,2,3,5)[j]*60/144-.08
            f=ease((t-entry)/.28)*ease((count/FPS-t-.05*j)/.32)
            if f<=0:continue
            idx=max(0,k-delay)
            travel=(1-f)*232
            on_stage(canvas,frames[idx],x+(-1 if x<W/2 else 1)*travel*.52,
                     y+(-1 if y<H/2 else 1)*travel,260+9*pulse,angle)
    im=Image.fromarray(canvas)
    if shot.start+i<FPS*2:
        label=badge()
        im.paste(label,(12,12),label)
    return im

def encode_clip(seconds,render_shot,check,progress=None):
    """Render one bounded shot at a time, with continuous video and audio timestamps."""
    total=frame_count(seconds)
    check()
    out=BytesIO()
    idx=secrets.token_hex(16)
    with av.open(out,'w',format='mp4',options={'movflags':'use_metadata_tags'}) as mp4:
        mp4.metadata['comment']='AI-generated pet video / PetTimeMachine-Local'
        mp4.metadata['AIGC']=json.dumps({'Label':'1','ContentProducer':'PetTimeMachine-Local','ProduceID':idx,
            'ReservedCode1':'','ContentPropagator':'PetTimeMachine-Local','PropagateID':idx,'ReservedCode2':''},separators=(',',':'))
        stream=mp4.add_stream('libx264',rate=FPS)
        stream.width,stream.height,stream.pix_fmt=W,H,'yuv420p'
        stream.thread_count=3
        stream.options={'preset':'veryfast','crf':'18','maxrate':'2900k','bufsize':'1500k',
                        'profile':'main','g':str(FPS*2)}
        track=mp4.add_stream('aac',rate=48000)
        track.layout='mono'
        track.bit_rate=96000
        music=soundtrack(seconds)
        if len(music)!=seconds*48000:raise ValueError('Incorrect audio duration')
        # Feed the audio in presentation order alongside the H.264 frames.
        bg=None
        for shot in timeline(seconds):
            check()
            frames=render_shot(shot)
            if len(frames)!=shot.length:raise ValueError('Incomplete dance shot')
            if bg is None:bg=studio_colour(frames)
            for j in range(shot.length):
                i=shot.start+j
                if j%4==0:check()
                lo=i*48000//FPS
                hi=(i+1)*48000//FPS
                samples=av.AudioFrame.from_ndarray(music[None,lo:hi],format='fltp',layout='mono')
                samples.sample_rate=48000
                samples.time_base=Fraction(1,48000)
                samples.pts=lo
                for packet in track.encode(samples):mp4.mux(packet)
                frame=av.VideoFrame.from_image(compose(frames,j,shot,bg))
                frame.pts=i
                for packet in stream.encode(frame):mp4.mux(packet)
                if progress and (j%15==14 or j+1==shot.length):
                    progress(i+1)
            del frames
        check()
        for packet in stream.encode():mp4.mux(packet)
        for packet in track.encode():mp4.mux(packet)
    data=out.getvalue()
    if data[4:8]!=b'ftyp' or len(data)>MAX_MP4_BYTES:raise ValueError('Invalid MP4 size')
    return data
