"""CPU preparation of fixed pet dance pose embeddings. No uploads involved."""
import hashlib
import json
import os

from .video_prompts import MODELS

from .paths import KLEIN
PROMPTS={kind: (
    f'Restage this exact {kind} dancing. Photorealistic full body studio photograph. '
    f'The {kind} stands straight up tall on its two hind legs like a person, facing the camera, '
    'with both hind feet planted apart on the ground. One front paw raised high next to its ear '
    'waving at the camera, the other front paw bent forward at chest level. Very cute expression '
    'with bright open eyes. Big round head, fluffy short body. Keep the exact same face, '
    'asymmetric coat markings, eye color and fur of this pet. Bare animal. The full body from '
    'its ears down to the two hind feet is visible, centered, with white space all around. '
    'Completely plain pure white seamless background and white floor, soft contact shadow, '
    'bright softbox lighting, high detail, crisp focus.'
    ) for kind in ('cat','dog')}
# Only applied when two blue irises are visible in the segmented cat.
PROMPTS['blue']=("A photograph of this very same fluffy cat in a joyful dance, on a plain white seamless studio floor. The identity of this cat must match the reference. Preserve the exact original face shape, fur length, base coat and patches. The cat has very distinct deep sapphire blue eyes with black pupils and pink nose. Keep both eyes vivid blue. Cool neutral light, same fur colours, natural shadows. The cat stands upright on its two hind paws, its weight on one leg, with one front paw high by its ear, other paw bent near the chest, about to hop. Entire body visible from tips of ears to hind paws, centered and facing the viewer. White space around the pet, highly realistic soft fur.")
PROMPTS['blue-point']=("Restage this exact same blue-eyed bicolor Ragdoll cat dancing upright on its two hind legs. A white fluffy longhaired cat with a cool smoky grey mask on both cheeks around the eyes and ears. Brilliant deep blue irises, round black pupils, a broad white triangular blaze running up the nose, white muzzle, tiny pink nose, fluffy white chest, white forelegs and paws. Match the exact facial features and markings in the reference. Beautiful soft neutral daylight, no color cast. Full body visible, one front paw waving beside its head and the other reaching forward at chest height, weight shifted onto one hind foot. Big head, short fluffy body. Plain pure white studio backdrop with a subtle shadow, centered from ear tips to toes, realistic full body photograph.")
SIG=hashlib.sha256(json.dumps(PROMPTS,sort_keys=True).encode()).hexdigest()[:16]
CACHE=MODELS/('dance-pose-'+SIG+'.safetensors')

def prepare():
    import torch
    from diffusers import Flux2KleinPipeline
    from transformers import AutoTokenizer,Qwen3ForCausalLM
    from safetensors.torch import save_file
    os.umask(0o077)
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(KLEIN/'tokenizer',local_files_only=True)
    encoder=Qwen3ForCausalLM.from_pretrained(KLEIN/'text_encoder',dtype=torch.float32,
                                           local_files_only=True,use_safetensors=True).eval()
    data={}
    with torch.inference_mode():
        for key,text in PROMPTS.items():
            emb=Flux2KleinPipeline._get_qwen3_prompt_embeds(encoder,tok,text,device=torch.device('cpu'))
            if tuple(emb.shape)!=(1,512,7680) or not torch.isfinite(emb).all():
                raise RuntimeError('Invalid pose encoding')
            data[key]=emb.to(torch.bfloat16).contiguous()
            print('Encoded',key,tuple(emb.shape),flush=True)
    tmp=CACHE.with_suffix('.new')
    save_file(data,str(tmp),metadata={'signature':SIG})
    tmp.replace(CACHE)

if __name__=='__main__':
    prepare()
