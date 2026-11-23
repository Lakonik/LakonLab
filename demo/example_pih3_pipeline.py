import torch
from diffusers import ComponentsManager
from diffusers.utils import encode_video, load_image
from lakonlab.models.architectures import RGBColorEncoder
from lakonlab.models.architectures.diffusers.attention import default_attention_backend, set_attention_backends
from lakonlab.models.architectures.diffusers.minimax_h3 import MiniMaxH3SolAttnProcessor
from lakonlab.models.diffusions.schedulers import FlowEulerODEScheduler
from lakonlab.ops import quantize_frozen_linears
from lakonlab.pipelines.pipeline_minimax_h3 import MiniMaxH3DWDBlocks
from lakonlab.pipelines.utils import load_lakonlab_adapter

NUM_STEPS = 4  # 2 or 4
ADAPTER_NAME = f'pi_h3_1_5_{NUM_STEPS}step_dwd_adapter'

# load base pipeline (the VAE only encodes the keyframes, the DWD head decodes the pixels)
manager = ComponentsManager()
pipe = MiniMaxH3DWDBlocks().init_pipeline('multimodalart/MiniMax-H3-Pruned', components_manager=manager)
pipe.load_components(
    names=['text_encoder', 'tokenizer', 'processor', 'vae', 'audio_vae', 'transformer'],
    dtype=torch.bfloat16, trust_remote_code=True)
# load adapter
load_lakonlab_adapter(pipe, 'Lakonik/pi-H3', subfolder=ADAPTER_NAME)

# FP8 W8A8
pipe.transformer.requires_grad_(False)
quantize_frozen_linears(pipe.transformer, exclude_keys=['lora', 'norm_out', 'proj_out', 'dwd_linear_head'])
pipe.text_encoder.requires_grad_(False)
quantize_frozen_linears(pipe.text_encoder, exclude_keys=['lm_head'])
torch.cuda.empty_cache()
# the fastest installed attention kernels for the GPU (the DWD pixel refiner takes variable-length windows)
set_attention_backends(pipe.transformer, backend=default_attention_backend('dense'), overrides={
    'self.dwd_pixel_refiner': default_attention_backend('varlen')})
# Sol sparse attention after the first 2 blocks (requires lakonlab[sol]; remove this loop for dense attention)
for block in pipe.transformer.transformer_blocks[2:]:
    block.attn.set_processor(MiniMaxH3SolAttnProcessor())
    block.attn.set_attention_backend(default_attention_backend('short'))  # for the short prefix query rows

pipe.update_components(
    scheduler=FlowEulerODEScheduler(
        num_train_timesteps=1, shift=12.0, max_raw_t=1.0, final_step_size_scale=0.5),
    audio_scheduler=FlowEulerODEScheduler(
        num_train_timesteps=1, shift=3.0, max_raw_t=1.0, final_step_size_scale=0.5))

pipe.to('cuda')

color_encoder = RGBColorEncoder(
    use_affine_norm=True, mean=(-0.03, -0.088, -0.188), std=(0.458, 0.448, 0.45)).cuda()

# Text-to-video+audio example
prompt = ('integrated_multimodal_description: [Shot 1] Live-action, epic cinematic, a slow push-in through a dim, '
          'dusty server room overgrown with thick cobwebs, a single ancient computer monitor glowing at the center of '
          'the frame showing a progress bar stuck at "99%", a skeleton in an office chair slumped in front of it with '
          'one bony finger still on the mouse, dust drifting through a shaft of cold light. A deep, gravelly '
          'movie-trailer narrator (S1) says off-screen: <d>[English] In a world where your render outlived '
          'you...</d>\n\noverall_soundscape: A low electrical hum, the slow creak of the office chair, and a single '
          'cooling fan rattling and winding down.\n\nnon_diegetic_music: Ominous low brass and taiko drums build '
          'slowly.')
out = pipe(
    prompt=prompt,
    height=768,
    width=1344,
    num_frames=124,  # 5 s at H3's fixed 24 fps, rounded to 17n + 5
    num_inference_steps=NUM_STEPS,
    generator=torch.Generator().manual_seed(42),
    output=['dwd_pixels', 'audio', 'sampling_rate'])
video = out.pop('dwd_pixels')
video = color_encoder.decode(video).add_(1).mul_(0.5)
encode_video(
    video[0].permute(1, 2, 3, 0).cpu().numpy(), fps=24, output_path='minimax_h3_dwd_t2va.mp4',
    audio=out['audio'][0], audio_sample_rate=out['sampling_rate'])

# Image-to-video+audio example
prompt = ('For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully '
          'referenced.\n\nintegrated_multimodal_description: [Shot 1] Live-action, candid street photography look '
          'with shallow depth of field, the three people shown in <Picture 1> walk along a sunlit European city '
          'street, preserving their exact positions: the woman in the red sleeveless top at the left foreground '
          'walking away from the camera, the young man in the blue plaid short-sleeve shirt at the center with his '
          'head turned back over his left shoulder toward the woman in red, and his girlfriend in the light blue '
          'sleeveless top at the right, staring at him with her mouth open in disbelief. The blurred stone buildings '
          "and warm afternoon light are preserved. The camera holds a static shot. The man's head keeps turning "
          'further toward the woman in red, his whole upper body twisting now, and he stumbles slightly on the '
          "pavement as he stops watching where he's walking. His girlfriend's expression sharpens, she yanks her hand "
          'free from his and smacks him on the upper arm with her open palm. The girlfriend with an offended, sharp, '
          'loud voice (S1) says: <d>[Spanish] ¿En serio?</d> He flinches and snaps his head back toward her, raising '
          'both hands in front of his chest. The woman in red glances back over her right shoulder with a small smirk '
          'and keeps walking out of the left edge of the frame.\n\noverall_soundscape: Footsteps on stone pavement, '
          'distant city traffic, the slap of a palm on a cloth sleeve, and a faint murmur of pedestrians in the '
          'background.\n\nnon_diegetic_music: N/A')
image = load_image(
    'https://huggingface.co/spaces/Lakonik/pi-H3/resolve/main/demo/examples/minimax_h3/distracted_boyfriend.webp')
out = pipe(
    prompt=prompt,
    image=image,
    num_frames=124,
    num_inference_steps=NUM_STEPS,
    generator=torch.Generator().manual_seed(42),
    output=['dwd_pixels', 'audio', 'sampling_rate'])
video = out.pop('dwd_pixels')
video = color_encoder.decode(video).add_(1).mul_(0.5)
encode_video(
    video[0].permute(1, 2, 3, 0).cpu().numpy(), fps=24, output_path='minimax_h3_dwd_i2va.mp4',
    audio=out['audio'][0], audio_sample_rate=out['sampling_rate'])
