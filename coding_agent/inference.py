import datetime
import os
from diffusers import StableDiffusionXLPipeline
import torch

from PIL import Image
import torch
from transformers import AutoTokenizer


from config import Config
from utils import check_prompt_length



def generate_image(prompt:str, negative_prompt:str | None=None, config: Config|None = None):
    # Ładujemy tokenizer SDXL / CLIP
    validation_tokenizer = AutoTokenizer.from_pretrained(
        "openai/clip-vit-large-patch14"  # albo taki jak w SDXL pipeline
    )
    check_prompt_length(prompt, validation_tokenizer)
    prompt_folder = f"image_gen_results/{prompt[:10].replace(' ', '_')}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}"

    os.mkdir(prompt_folder)
    if negative_prompt is None:
        negative_prompt = ""
    else:
        negative_prompt += ","
    negative_prompt += config.DEFAULT_NEGATIVE_PROMPT
        
    
    # we should save whole paremeters set - so that we can test and chose the best
    with open(f"{prompt_folder}/prompt.txt", "w") as file:
        file.write(f"PROMPT:{prompt}\n")
        for field_name, field_value in config.__dict__.items():
            file.write(f"{field_name}: {field_value}\n")
    
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
    )
    pipe.to("cuda")

    

    images = pipe(
        prompt,
        negative_prompt=negative_prompt,
        height=config.HEIGHT,
        width=config.WIDTH,
        num_inference_steps=config.NUM_INFERENCE_STEPS,
        num_images_per_prompt=config.NUM_IMAGES_PER_PROMPT,
        # guidance_scale=config.GUIDANCE_SCALE,
        # callback_on_step_end=config.CALLBACK,
        # eta=eta,
        # max_embeddings_multiples=max_embeddings_multiples,
        ).images
    for image_idx, image in enumerate(images):
        image.save(f"{prompt_folder}/output_{image_idx}.png")
    