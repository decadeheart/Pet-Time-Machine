"""Re-stage the pet on a white cyclorama before synthesising motion."""
from PIL import Image
import torch
from diffusers import Flux2KleinPipeline
from safetensors.torch import load_file
from .klein import Klein,available_gib,streamed_blocks,DT
from .video_pose_prompts import CACHE,KLEIN,PROMPTS

class DancePose(Klein):
    def __init__(self):
        self.embeds=load_file(str(CACHE),device='cpu')
        if set(self.embeds)!=set(PROMPTS):raise RuntimeError('Missing dance poses')
        self.pipe=Flux2KleinPipeline.from_pretrained(KLEIN,dtype=DT,local_files_only=True,
                                    text_encoder=None,tokenizer=None,use_safetensors=True)
        self.pipe.set_progress_bar_config(disable=True)
        self.host=[(m,m.state_dict()) for m in (self.pipe.transformer,self.pipe.vae)]
        self.hooks=[]
        self.loaded=False

    @torch.inference_mode()
    def pose(self,im,pet,check,seed=1924):
        def checkpoint(pipe,index,timestep,kwargs):
            torch.cuda.synchronize()
            check()
            return kwargs
        check()
        ref=im.convert('RGB')
        ref.thumbnail((624,624),Image.Resampling.LANCZOS)
        try:
            self.stage(streamed_blocks(available_gib()))
            check()
            result=self.pipe(image=ref,width=512,height=704,prompt_embeds=self.embeds[pet].to('cuda'),
                             guidance_scale=1.0,num_inference_steps=4,num_images_per_prompt=1,
                             generator=torch.Generator(device='cuda').manual_seed(seed),
                             callback_on_step_end=checkpoint,output_type='pil').images[0]
            torch.cuda.synchronize()
            check()
            return result
        finally:
            self.release()
