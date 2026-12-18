"""Prepare a fixed, local T5 prompt bank. This process never receives a photo."""
import hashlib
import json
import os

os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1')
from .paths import VIDEO as MODELS
MODEL='ltxv-2b-0.9.8-distilled.safetensors'
ENCODER='t5xxl_fp16.safetensors'
HASHES={MODEL:'76aa8c4786af752fa6f951947129d5290c3c6c0b2fadcadea6b5e114ae2cad8f',
        ENCODER:'6e480b09fae049a72d2a8c5fbccb8d3e92febeb233bbe9dfe7256958a9167635'}
PROMPTS={'dog': (
    'A full body video of an adorable real dog dancing energetically on two hind legs. '
    'Facing the camera, the pet bounces up and down and steps from side to side to the beat. '
    'It raises one front paw high in the air, then the other, pumping both front paws up and '
    'down in quick succession like a little boxer. Its furry head bobs with the rhythm. '
    'Continuous fluid dancing, the feet stay on the floor. Static frontal camera, white studio '
    'floor and pure white background. Realistic fur and whiskers, bright soft light.'
    )}
PROMPTS.update({kind+'-tap':(
    f'The same cute {kind} quickly runs forward towards the stationary camera. The {kind} '
    'leans its face in very close to the lens. It reaches out with one front paw to boop '
    'the camera. The soft paw pads come so close they touch the glass lens. Extreme wide '
    'angle close-up of a happy face with a huge nose and sparkling curious eyes looking '
    'directly into the camera. Realistic fur, a seamless pure white studio background.'
    ) for kind in ('cat','dog')})
PROMPTS['cat']=(
    'The real cat is doing a very cute little dance. It stands on its hind paws and rocks its '
    'whole body from side to side while swinging both front paws together to the left and to the right. '
    'The head tilts from side to side and the hips sway in the opposite direction. '
    'Lively, loose, bouncy dance, fast footwork, soft fur in motion. Fixed camera follows the complete animal '
    'on a pure white background, smooth natural motion, consistent face, vivid eyes.')
PROMPTS['blue']=('This same cat with vivid sapphire blue eyes and matching fur markings is dancing on two hind legs. '
                 'Its irises are bright blue. '+PROMPTS['cat'])
PROMPTS['blue-tap']=(
    'A realistic close up of the same cat with two deep sapphire blue eyes. The fluffy cat quickly walks '
    'straight towards the camera, reaching its soft paw forward to touch the wide angle lens. Its face fills '
    'the frame and its bright blue eyes stare curiously into the camera. Clear dark pupils, detailed whiskers, '
    'soft fluffy fur, the same markings, pure white background, neutral light.')
SIG=hashlib.sha256(json.dumps(PROMPTS,sort_keys=True).encode()).hexdigest()[:16]
CACHE=MODELS/('dance-motion-'+SIG+'.safetensors')

def verify(file):
    with (MODELS/file).open('rb') as fp:
        if hashlib.file_digest(fp,'sha256').hexdigest()!=HASHES[file]:
            raise RuntimeError('Incorrect model checksum: '+file)

def prepare():
    import torch
    import sentencepiece
    from safetensors.torch import load_file,save_file
    from transformers import T5Config,T5EncoderModel
    os.umask(0o077)
    torch.set_num_threads(4)
    verify(ENCODER)
    tok=sentencepiece.SentencePieceProcessor(model_file=str(MODELS/'tokenizer/spiece.model'))
    config=T5Config.from_pretrained(MODELS/'text_encoder',local_files_only=True)
    with torch.device('meta'):
        model=T5EncoderModel(config)
    weights=load_file(str(MODELS/ENCODER),device='cpu')
    model.load_state_dict(weights,strict=True,assign=True)
    del weights
    # T5-XXL overflows in float16. One-off CPU encode keeps the GPU free.
    model=model.eval().float()
    bank={}
    with torch.inference_mode():
        for tag,text in PROMPTS.items():
            ids=torch.tensor([tok.encode(text)+[tok.eos_id()]],dtype=torch.long)
            result=model(input_ids=ids,attention_mask=torch.ones_like(ids)).last_hidden_state
            if result.shape[-1]!=4096 or not torch.isfinite(result).all():
                raise RuntimeError('Invalid prompt encoding')
            bank[tag]=result.to(torch.bfloat16).contiguous()
            print('Encoded',tag,tuple(result.shape),flush=True)
    tmp=CACHE.with_suffix('.new')
    save_file(bank,str(tmp),metadata={'prompt_signature':SIG,'source':HASHES[ENCODER]})
    tmp.replace(CACHE)

if __name__=='__main__':
    prepare()
