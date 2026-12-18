"""CUDA reference-image editing with a fixed, precomputed positive prompt per choice."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import secrets
import subprocess
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false")
import torch
import psutil
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from diffusers import Flux2KleinPipeline
from safetensors.torch import load_file, save_file
from engine import AGES, SIZE, portrait_prompt

from .paths import MODELS, KLEIN as MODEL
PROMPTS={f"{s}{m}":portrait_prompt(s,m) for s in AGES for m in AGES[s]}
SIG=hashlib.sha256(json.dumps(PROMPTS,sort_keys=True).encode()).hexdigest()[:16]
CACHE=MODELS/("pet-embeds-"+SIG+".safetensors")
DT=torch.bfloat16
GiB=1024**3
torch.set_num_threads(4)
os.umask(0o077)

SMI=Path('/usr/lib/wsl/lib/nvidia-smi')
FULL_GIB=11.3
SHARED_GIB=4.9
HEADROOM_GIB=3.5

def streamed_blocks(free):
    if free>=FULL_GIB:return 0
    if free>=8.9:return 12
    if free>=8:return 16
    # Keep two dual-stream blocks resident only when spare memory permits it.
    # The smallest tier streams all 20 single and 5 dual blocks individually.
    return 23 if free>=5.2 else 25

def prepare_transfers(transformer):
    # Only the repeatedly streamed tail needs page-locked RAM (at most 2.75 GiB).
    # Prepare it before taking requests on a shared GPU, never on a small host.
    if psutil.virtual_memory().available<16*GiB or not streamed_blocks(available_gib()):
        return
    try:
        for block in transformer.single_transformer_blocks[-12:]:
            block.load_state_dict({name:t.pin_memory() for name,t in block.state_dict().items()},assign=True)
    except RuntimeError:
        print('Pinned memory unavailable; using regular CPU weights.',flush=True)

def available_gib():
    # WSL's CUDA allocator reported 14.7 GiB free with only 9.4 GiB physically free.
    # Ask the host too so that WDDM won't start paging model weights mid-edit.
    free=torch.cuda.mem_get_info()[0]/GiB
    if SMI.exists():
        try:
            mib=subprocess.check_output([str(SMI),'-i','0','--query-gpu=memory.free',
                   '--format=csv,noheader,nounits'],timeout=1.5,stderr=subprocess.DEVNULL)
            free=min(free,int(mib.strip())/1024)
        except (OSError,subprocess.SubprocessError,ValueError):
            return 0.
    return free

def room(needed):
    return available_gib() >= needed


def stage_block(block, args):
    block.to('cuda',non_blocking=True)

def restore_after_forward(block):
    # Keep the immutable CPU tensors. Rebinding them drops the GPU copy without
    # an expensive PCIe copy back to RAM. No quantization or change in precision.
    cpu=block.state_dict()
    def restore(module,args,out):
        module.load_state_dict(cpu,assign=True)
    return restore

@torch.inference_mode()
def compile_prompts():
    """This one-time step needs no photos. The text encoder exits before image inference."""
    from transformers import AutoTokenizer, Qwen3ForCausalLM
    if CACHE.exists():
        print('Prompt cache present')
        return
    # The initial prompt bank is small and can be prepared on a CPU.
    device=torch.device('cuda' if torch.cuda.is_available() and room(10.0) else 'cpu')
    dtype=DT if device.type=='cuda' else torch.float32
    print('Preparing photo embeddings on',device,flush=True)
    tok=AutoTokenizer.from_pretrained(MODEL/'tokenizer',local_files_only=True)
    encoder=Qwen3ForCausalLM.from_pretrained(MODEL/'text_encoder',dtype=dtype,local_files_only=True,
                     use_safetensors=True).eval().to(device)
    data={}
    for key,text in PROMPTS.items():
        emb=Flux2KleinPipeline._get_qwen3_prompt_embeds(encoder,tok,text,device=device)
        if tuple(emb.shape)!=(1,512,7680) or not torch.isfinite(emb).all():
            raise ValueError('Invalid photo prompt encoding')
        data[key]=emb.to(DT).contiguous().cpu()
        print('Encoded',key,tuple(emb.shape),flush=True)
    tmp=CACHE.with_suffix('.new')
    save_file(data,str(tmp),metadata={'revision':'e7b7dc27f91deacad38e78976d1f2b499d76a294','signature':SIG})
    tmp.replace(CACHE)
    print('Prompt cache ready.',flush=True)

class Klein:
    def __init__(self):
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        self.embeds=load_file(str(CACHE),device='cpu')
        if set(self.embeds)!=set(PROMPTS):raise ValueError('Unexpected prompt cache')
        self.pipe=Flux2KleinPipeline.from_pretrained(MODEL,dtype=DT,local_files_only=True,
                                 text_encoder=None,tokenizer=None,use_safetensors=True)
        self.pipe.set_progress_bar_config(disable=True)
        prepare_transfers(self.pipe.transformer)
        self.host=[(m,m.state_dict()) for m in (self.pipe.transformer,self.pipe.vae)]
        self.hooks=[]
        self.loaded=False
        self.last=0
        print('Model ready in system RAM',torch.cuda.get_device_name(),flush=True)

    def stage(self,count):
        self.loaded=True
        self.streamed=count
        # All components stay on the GPU when there is room. Otherwise stream
        # the tail through it one block at a time, including dual-stream blocks.
        self.pipe.vae.to('cuda',non_blocking=True)
        singles=len(self.pipe.transformer.single_transformer_blocks)
        for name,part in self.pipe.transformer.named_children():
            if count and name in ('single_transformer_blocks','transformer_blocks'):
                tail=count if name=='single_transformer_blocks' else max(0,count-singles)
                for i,block in enumerate(part):
                    if i>=len(part)-tail:
                        self.hooks.append(block.register_forward_pre_hook(stage_block))
                        self.hooks.append(block.register_forward_hook(restore_after_forward(block),always_call=True))
                    else:
                        block.to('cuda',non_blocking=True)
            else:
                part.to('cuda',non_blocking=True)

    def release(self):
        if self.loaded:
            for hook in self.hooks:hook.remove()
            self.hooks.clear()
            for model,cpu in self.host:
                model.load_state_dict(cpu,assign=True)
            self.loaded=False
        torch.cuda.empty_cache()

    def ready(self):
        free=available_gib()
        if self.loaded and (time.monotonic()-self.last>26 or free<HEADROOM_GIB
                            or (self.streamed>16 and free>=8)):
            self.release()
            free=available_gib()
        self.free_gib=free
        return free >= (HEADROOM_GIB if self.loaded else SHARED_GIB)

    @torch.inference_mode()
    def render(self,im,species,month,seed=None,check=None):
        def checkpoint(pipe,index,timestep,kwargs):
            if check:
                torch.cuda.synchronize()
                check()
            return kwargs
        began=time.perf_counter()
        if not self.ready():raise MemoryError('GPU in use')
        key=species+str(month)
        emb=self.embeds[key]
        torch.cuda.reset_peak_memory_stats()
        if not self.loaded:
            self.stage(streamed_blocks(self.free_gib))
        torch.cuda.synchronize()
        loaded=time.perf_counter()
        # Do not crop off ears or paws on portrait photos.
        im=im.convert('RGB')
        im.thumbnail((SIZE,SIZE),Image.Resampling.LANCZOS)
        g=torch.Generator(device='cuda').manual_seed(seed if seed is not None else secrets.randbits(32))
        result=self.pipe(image=im,width=SIZE,height=SIZE,prompt_embeds=emb.to('cuda'),
                         guidance_scale=1.0,num_inference_steps=4,num_images_per_prompt=1,
                         generator=g,callback_on_step_end=checkpoint,output_type='pil').images[0]
        torch.cuda.synchronize()
        inferred=time.perf_counter()
        result.info.clear()
        idx=secrets.token_hex(16)
        meta=PngInfo()
        meta.add_text('Description','AI-generated pet portrait, imagined younger appearance.')
        meta.add_text('AIGC',json.dumps({'AIGC':{'Label':'1','ContentProducer':'PetTimeMachine-Local','ProduceID':idx,
                      'ReservedCode1':'','ContentPropagator':'PetTimeMachine-Local','PropagateID':idx,'ReservedCode2':''}},separators=(',',':')))
        out=BytesIO()
        result.save(out,format='PNG',compress_level=2,pnginfo=meta)
        self.last=time.monotonic()
        perf={'streamed':self.streamed,'free_GiB':round(self.free_gib,2),
              'stage_s':round(loaded-began,3),'edit_s':round(inferred-loaded,3),
              'total_s':round(time.perf_counter()-began,3),
              'peak_GiB':round(torch.cuda.max_memory_allocated()/GiB,2),
              'reserved_GiB':round(torch.cuda.max_memory_reserved()/GiB,2)}
        torch.cuda.empty_cache()
        return out.getvalue(),perf
