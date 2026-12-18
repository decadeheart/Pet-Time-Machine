"""Single-image, local LTX-Video 2B inference. No network, temp photos or user prompts."""
from contextlib import contextmanager
from time import perf_counter
from .video_dance import DancePose
from .video_coat import Coat
import cv2

from .video_prompts import MODELS, MODEL, CACHE, PROMPTS
from .video_export import encode_clip
from .video_timeline import DEFAULT_SECONDS, FPS as OUTPUT_FPS, frame_count
from .klein import available_gib,stage_block,restore_after_forward
import numpy as np
from PIL import Image, ImageOps
import torch
from safetensors.torch import load_file
from diffusers import AutoencoderKLLTXVideo, LTXVideoTransformer3DModel
from diffusers.loaders.single_file_utils import (
    convert_ltx_transformer_checkpoint_to_diffusers, convert_ltx_vae_checkpoint_to_diffusers,
)

# LTXV 0.9.8 distilled first pass, followed by the final denoise at native
# resolution. No second spatial upscaler, classifier-free guidance or cloud calls.
SIGMAS=(1., .9937, .9875, .9812, .975, .9094, .725, .4219, 0.)
DT=torch.bfloat16
GiB=1024**3
CONDITIONING_FPS=20
LATENT_FRAMES=13  # (13-1)*8+1 = 97 frames

def components(state):
    # Only load safetensors. Never execute a downloaded checkpoint or Python module.
    vae_weights=convert_ltx_vae_checkpoint_to_diffusers(state)
    transformer_weights=convert_ltx_transformer_checkpoint_to_diffusers(state)
    with torch.device('meta'):
        transformer=LTXVideoTransformer3DModel()
        vae=AutoencoderKLLTXVideo(
            block_out_channels=(128,256,512,1024,2048),
            down_block_types=('LTXVideo095DownBlock3D',)*4,
            decoder_block_out_channels=(256,512,1024),
            layers_per_block=(4,6,6,2,2),decoder_layers_per_block=(5,5,5,5),
            spatio_temporal_scaling=(True,)*4,decoder_spatio_temporal_scaling=(True,)*3,
            decoder_inject_noise=(False,)*4,
            downsample_type=('spatial','temporal','spatiotemporal','spatiotemporal'),
            upsample_residual=(True,)*3,upsample_factor=(2,)*3,
            timestep_conditioning=True,spatial_compression_ratio=32,temporal_compression_ratio=8)
    transformer.load_state_dict(transformer_weights,assign=True,strict=True)
    vae.load_state_dict(vae_weights,assign=True,strict=True)
    return transformer.eval(),vae.eval()

def prepare_image(image):
    # The studio pose has white headroom and an even margin below the feet.
    return ImageOps.fit(image.convert('RGB'),(384,512),Image.Resampling.LANCZOS)

def blend_chunks(chunks):
    # Consecutive 5-latent windows share 2 latents (9 output frames).
    output=None
    for part in chunks:
        if output is None:
            output=part
            continue
        weight=np.linspace(0,1,9,dtype=np.float32)[:,None,None,None]
        seam=np.rint(output[-9:]*(1-weight)+part[:9]*weight).astype(np.uint8)
        output=np.concatenate((output[:-9],seam,part[9:]))
    return output

def dance_activity(frames):
    # Measure sustained movement BEFORE compositing. A cut, waving corner
    # copies or a camera zoom cannot hide a mostly static performance.
    luma=np.stack([cv2.resize(cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY),(96,128),
        interpolation=cv2.INTER_AREA)[12:107,14:82] for frame in frames[::4]])
    delta=np.abs(np.diff(luma.astype(np.int16),axis=0)).mean(axis=(1,2))
    return float(np.median(delta))

class VideoEngine:
    def __init__(self):
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        self.bank=load_file(str(CACHE),device='cpu')
        if set(self.bank)!=set(PROMPTS):raise RuntimeError('Missing short-video prompt')
        self.transformer,self.vae=components(load_file(str(MODELS/MODEL),device='cpu'))
        self.dancer=DancePose()
        self.coat=Coat()
        self.active=None
        print('Short video model ready in RAM',flush=True)

    def release(self):
        if self.dancer.loaded:self.dancer.release()
        if self.active is not None:
            module,cpu=self.active
            module.load_state_dict(cpu,assign=True)
            self.active=None
        torch.cuda.empty_cache()

    @contextmanager
    def on_gpu(self,module,check):
        # Rebind the original CPU weights at phase boundaries. Never keep both
        # the decoder and transformer on the GPU while synthesizing motion.
        check()
        self.active=(module,module.state_dict())
        hooks=[]
        try:
            if self.compact and module is self.transformer:
                # On a shared 16 GiB card, stream the last twelve blocks from
                # host RAM. Only the active block needs a second GPU copy.
                blocks=module.transformer_blocks
                try:
                    module.transformer_blocks=blocks[:-12]
                    module.to('cuda',non_blocking=True)
                finally:
                    module.transformer_blocks=blocks
                for block in blocks[-12:]:
                    hooks.append(block.register_forward_pre_hook(stage_block))
                    hooks.append(block.register_forward_hook(restore_after_forward(block),always_call=True))
            else:
                module.to('cuda',non_blocking=True)
            torch.cuda.synchronize()
            check()
            yield
            torch.cuda.synchronize()
        finally:
            for hook in hooks:hook.remove()
            self.release()

    def motion(self,im,pet,gen,check):
        pixels=torch.from_numpy(np.array(im)).permute(2,0,1)[None,:,None]
        mean=self.vae.latents_mean.reshape(1,-1,1,1,1).to('cuda',torch.float32)
        std=self.vae.latents_std.reshape(1,-1,1,1,1).to('cuda',torch.float32)
        with self.on_gpu(self.vae.encoder,check):
            initial=self.vae.encode((pixels.to('cuda')/127.5-1).to(DT)).latent_dist.mode()
            initial=(initial.float()-mean)/std
        _,channels,_,h,w=initial.shape
        seq=LATENT_FRAMES*h*w
        x=torch.randn((1,seq,channels),device='cuda',generator=gen)
        x[:,:h*w]=initial.flatten(2).transpose(1,2)
        prompt=self.bank[pet].to('cuda',DT)
        # The input image is an exact first-frame constraint. Updates apply
        # only to the noisy future latents, which are denoised jointly.
        times=torch.ones((1,seq),device='cuda',dtype=torch.float32)
        times[:,:h*w]=0
        with self.on_gpu(self.transformer,check):
            for sigma,nxt in zip(SIGMAS,SIGMAS[1:]):
                pred=self.transformer(hidden_states=x.to(DT),encoder_hidden_states=prompt,
                     timestep=times*(1000*sigma),encoder_attention_mask=None,
                     num_frames=LATENT_FRAMES,height=h,width=w,
                     rope_interpolation_scale=(8/CONDITIONING_FPS,32,32),return_dict=False)[0]
                x[:,h*w:].add_(pred[:,h*w:].float(),alpha=nxt-sigma)
                torch.cuda.synchronize()
                check()
        z=x.transpose(1,2).reshape(1,channels,LATENT_FRAMES,h,w)*std+mean
        if not torch.isfinite(z).all():raise ValueError('Unstable latent')
        return (z*.975+.025*torch.randn(z.shape,device='cuda',generator=gen)).to(DT)

    def decode(self,z,check):
        timestep=torch.tensor([.05],device='cuda',dtype=DT)
        with self.on_gpu(self.vae.decoder,check):
            window=4 if self.compact else 5
            for begin in range(0,z.shape[2]-2,window-2):
                # Keep a two-latent overlap even for a shorter final chunk.
                check()
                v=self.vae.decode(z[:,:,begin:begin+window],timestep,return_dict=False)[0]
                rgb=(v[0].permute(1,2,3,0).float().clamp(-1,1)*127.5+127.5).round()
                yield rgb.to(torch.uint8).cpu().numpy()
                del v,rgb

    @torch.inference_mode()
    def render(self,im,pet,checkpoint,seed=None,*,seconds=DEFAULT_SECONDS,progress=None):
        frame_count(seconds)
        start=perf_counter()
        checkpoint()
        self.compact=available_gib()<8
        torch.cuda.reset_peak_memory_stats()
        # Fixed noise gives repeatable choreography. The input photo determines the subject.
        target,variant=self.coat.sample(im,pet,eyes=True)
        style='blue' if variant.startswith('blue') else pet
        beats=seed if seed is not None else 3005
        motion=decode=colour=0.
        profile=last=None
        try:
            pose=prepare_image(self.dancer.pose(im,variant,checkpoint))
            ready=perf_counter()

            def take(reference,key,noise,length):
                nonlocal motion,decode
                checkpoint()
                tick=perf_counter()
                gen=torch.Generator(device='cuda').manual_seed(noise)
                z=self.motion(reference,key,gen,checkpoint)
                inferred=perf_counter()
                motion+=inferred-tick
                # Keep only the approach. The rest of the second take is a hold.
                frames=blend_chunks(self.decode(z[:,:,:length],checkpoint))
                del z
                if len(frames)!=(length-1)*8+1:raise ValueError('Wrong frame count')
                decode+=perf_counter()-inferred
                return frames

            def render_shot(shot):
                nonlocal colour,profile,last
                if shot.close:
                    # Skip the lead-in and keep only the approach.
                    frames=take(pose,style+'-tap',421,9)[8:8+shot.length]
                else:
                    # Distinct noise for each window. Condition a continuation
                    # on the preceding ungraded frame to avoid double tinting.
                    reference=last if shot.follow else pose
                    noise=(beats+shot.start*1009)%(2**63)
                    frames=take(reference,style,noise,LATENT_FRAMES)
                    if shot.start==0 and dance_activity(frames)<8 and perf_counter()-start<25:
                        alternate=take(pose,style,1924,LATENT_FRAMES)
                        if dance_activity(alternate)>dance_activity(frames):frames=alternate
                        del alternate
                    if shot.start==0:
                        stamp=perf_counter()
                        profile=self.coat.profile(target,pet,frames,checkpoint,blue_eyes=(style=='blue'))
                        colour+=perf_counter()-stamp
                    # The first frame of a continuation is its input image.
                    offset=int(shot.follow)
                    frames=frames[offset:offset+shot.length]
                    last=Image.fromarray(frames[-1]) if not shot.follow else None
                stamp=perf_counter()
                self.coat.apply(profile,frames,checkpoint)
                colour+=perf_counter()-stamp
                return frames

            data=encode_clip(seconds,render_shot,checkpoint,progress)
        finally:
            self.release()
        encoded=perf_counter()
        stats={'pose_s':round(ready-start,2),'motion_s':round(motion,2),'decode_s':round(decode,2),
               'peak_GiB':round(torch.cuda.max_memory_allocated()/GiB,2),
               'reserved_GiB':round(torch.cuda.max_memory_reserved()/GiB,2)}
        stats['colour_s']=round(colour,2)
        stats['encode_s']=round(encoded-ready-motion-decode-colour,2)
        return data,stats
