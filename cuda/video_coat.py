"""One fixed colour transform per clip, measured on the animal only.

Uses an offline CPU segmentation model, never the background or an
unrelated reference image. No input pixels or colour profiles are saved.
"""
import hashlib

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights, deeplabv3_mobilenet_v3_large,
)
from .video_prompts import MODELS

WEIGHT='deeplabv3_mobilenet_v3_large-fc3c493d.pth'
SHA256='fc3c493d68e89cc31ef488c803d5d7dd2f3190fb570598faa49fef69be8e5e70'
PATH=MODELS/WEIGHT

class Coat:
    def __init__(self):
        with PATH.open('rb') as data:
            if hashlib.file_digest(data,'sha256').hexdigest()!=SHA256:
                raise ValueError('Invalid local segmentation weights')
        self.model=deeplabv3_mobilenet_v3_large(weights=None,weights_backbone=None,
                                               num_classes=21,aux_loss=True)
        self.model.load_state_dict(torch.load(PATH,map_location='cpu',weights_only=True))
        self.model.eval()
        weights=DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        self.ids={pet:weights.meta['categories'].index(pet) for pet in ('cat','dog')}
        self.transform=weights.transforms(resize_size=320)

    @torch.inference_mode()
    def sample(self,image,pet,*,eyes=False):
        # Letterbox for extreme aspect ratios. The model only sees the
        # current image, after it has passed the existing pet guard.
        small=image.convert('RGB')
        small.thumbnail((360,360),Image.Resampling.LANCZOS)
        w,h=small.size
        x,y=(360-w)//2,(360-h)//2
        square=Image.new('RGB',(360,360),(127,127,127))
        square.paste(small,(x,y))
        pred=self.model(self.transform(square)[None])['out'][0].softmax(0)[self.ids[pet]]
        prob=cv2.resize(pred.numpy(),(360,360))[y:y+h,x:x+w]
        mask=cv2.erode((prob>.72).astype(np.uint8),np.ones((5,5),np.uint8))
        if mask.sum()<max(700,.045*w*h):return None,pet
        rgb=np.asarray(small)
        lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
        variant=cat_variant(rgb,mask) if eyes and pet=='cat' else pet
        return lab[mask!=0],variant

    def match(self,target,pet,takes,check):
        check()
        if target is None:return False
        samples=[]
        for i in (4,31,61,88):
            check()
            group,_=self.sample(Image.fromarray(takes[0][i]),pet)
            if group is not None:samples.append(group)
        if len(samples)<2:return False
        lut=colour_lut(np.concatenate(samples),target)
        for take in takes:
            for i,frame in enumerate(take):
                if i%8==0:check()
                take[i]=correct(frame,lut)
        return True


def cat_variant(rgb,mask):
    # Require two similar, aligned blue irises inside the segmented cat.
    # A blue cushion, collar or single reflection is not sufficient.
    x,y,w,h=cv2.boundingRect(mask)
    hue,sat,val=cv2.split(cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV))
    blue=(mask!=0)&(hue>=89)&(hue<=129)&(sat>=55)&(val>=55)
    _,_,stats,centres=cv2.connectedComponentsWithStats(blue.astype(np.uint8))
    candidates=[]
    for (_,_,bw,bh,size),(cx,cy) in zip(stats[1:],centres[1:]):
        if (max(7,w*h*.00008)<=size<w*h*.028 and cy<y+.72*h
                and .4<bw/max(bh,1)<2.6 and bw<.20*w):
            candidates.append((size,cx,cy))
    candidates=sorted(candidates,reverse=True)[:8]
    for i,(area,ax,ay) in enumerate(candidates):
        for size,bx,by in candidates[i+1:]:
            dx=abs(bx-ax)
            if (size<area*.25 or not .11*w<dx<.65*w or abs(by-ay)>.27*dx
                    or not .0015<area/(dx*dx)<.21):continue
            # Distinguish a light blaze with darker, neutral sides from
            # a generic blue-eyed cat. Don't impose a breed on an uncertain match.
            yy,xx=np.ogrid[:mask.shape[0],:mask.shape[1]]
            centre=(ax+bx)/2
            row=(ay+by)/2
            band=(mask!=0)&(abs(yy-row)<dx*.36)
            face=band&(abs(xx-centre)<dx*.15)
            sides=band&(abs(xx-centre)>dx*.5)&(abs(xx-centre)<dx*.91)
            if min(face.sum(),sides.sum())>40:
                mid=np.median(rgb[face],axis=0)
                cheeks=np.median(rgb[sides],axis=0)
                if (mid.min()>178 and mid.mean()-cheeks.mean()>37 and
                        np.ptp(cheeks)<47 and np.median(val[mask!=0])>156):
                    return 'blue-point'
            return 'blue'
    return 'cat'


def colour_lut(generated,reference):
    # Work in CIELAB so brightness and chroma adjustments stay independent.
    # Smooth robust percentiles avoid fitting individual hairs, eyes or glare.
    probs=[10,25,50,75,90]
    src=np.percentile(generated,probs,axis=0)
    target=np.percentile(reference,probs,axis=0)
    axis=np.arange(256,dtype=np.float32)
    cols=[]
    for channel,limit in enumerate((38,14,19)):
        knots=src[:,channel]
        offsets=np.clip((target[:,channel]-knots)*.80,-limit,limit)
        delta=np.interp(axis,knots,offsets)
        if channel==0:
            # Keep dark pupils and the studio white point. Preserve texture
            # even on an animal photographed in very different light.
            delta*=np.clip(np.minimum(axis/38,(255-axis)/40),0,1)
        else:
            # Don't warm a green eye, or turn a pink nose green to match a
            # grey cat. Outside the fur palette taper back towards identity.
            distance=np.maximum(knots[0]-axis,axis-knots[-1])
            delta*=np.clip(1-distance/18,0,1)
        smooth=np.convolve(np.pad(delta,(9,9),mode='edge'),np.ones(19)/19,mode='valid')
        # Impose a positive slope even when a narrow colour range would
        # otherwise flatten detail or invert local contrast.
        slopes=np.clip(np.diff(smooth),-.56,.56)
        bounded=np.r_[0.,np.cumsum(slopes)]
        mid=round(knots[2])
        adjusted=axis+bounded+(smooth[mid]-bounded[mid])
        cols.append(adjusted)
    return np.clip(np.rint(np.stack(cols,axis=1)),0,255).astype(np.uint8).reshape(256,1,3)


def correct(frame,lut):
    # Never tint the seamless white or its soft shadow. A continuous ramp
    # around the white point avoids a changing edge around moving fur.
    lab=cv2.cvtColor(frame,cv2.COLOR_RGB2LAB)
    mapped=cv2.LUT(lab,lut)
    rgb=cv2.cvtColor(mapped,cv2.COLOR_LAB2RGB)
    mask=cv2.LUT(cv2.min(cv2.min(frame[:,:,0],frame[:,:,1]),frame[:,:,2]),
                 np.clip((244-np.arange(256))/38,0,1).astype(np.float32))
    return cv2.blendLinear(rgb,frame,mask,1-mask)
