import requests
import torch
import os
import io
from PIL import Image
import soundfile as sf
from transformers import AutoModelForCausalLM, AutoProcessor, GenerationConfig, BitsAndBytesConfig
from urllib.request import urlopen

import gc, torch
gc.collect()
torch.cuda.empty_cache()
torch.cuda.ipc_collect()

# Define model path
model_path = "microsoft/Phi-4-multimodal-instruct"

# Load model and processor
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
bnb_config = BitsAndBytesConfig(
    load_in_8bit=True,
    llm_int8_enable_fp32_cpu_offload=True,
)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    device_map="auto",
    max_memory={0: "10GiB", "cpu": "48GiB"},
    offload_folder="offload",
    offload_buffers=True,
    quantization_config=bnb_config,
    torch_dtype="auto",
    low_cpu_mem_usage=True,
    # if you do not use Ampere or later GPUs, change attention to "eager"
    _attn_implementation='eager',
)

model.eval()
model.requires_grad_(False)   
torch.set_grad_enabled(False)

# Load generation config
generation_config = GenerationConfig.from_pretrained(model_path)

# Define prompt structure
user_prompt = '<|user|>'
assistant_prompt = '<|assistant|>'
prompt_suffix = '<|end|>'

# Part 1: Image Processing
print("\n--- IMAGE PROCESSING ---")
image_url = 'https://www.ilankelman.org/stopsigns/australia.jpg'
prompt = f'{user_prompt}<|image_1|>What is shown in this image?{prompt_suffix}{assistant_prompt}'
print(f'>>> Prompt\n{prompt}')

# Download and open image
image = Image.open(requests.get(image_url, stream=True).raw)
image = image.resize((112,112))
inputs = processor(text=prompt, images=image, return_tensors='pt').to(model.device, dtype=model.dtype)

# Generate response
with torch.inference_mode():
  generate_ids = model.generate(
      **inputs,
      max_new_tokens=128,
      use_cache=False,
      num_logits_to_keep=1,
      generation_config=generation_config,
  )

generate_ids = generate_ids[:, inputs['input_ids'].shape[1]:]
response = processor.batch_decode(
    generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
)[0]
print(f'>>> Response\n{response}')

# Part 2: Audio Processing
print("\n--- AUDIO PROCESSING ---")
audio_url = "https://upload.wikimedia.org/wikipedia/commons/b/b0/Barbara_Sahakian_BBC_Radio4_The_Life_Scientific_29_May_2012_b01j5j24.flac"
speech_prompt = "Transcribe the audio to text, and then translate the audio to French. Use <sep> as a separator between the original transcript and the translation."
prompt = f'{user_prompt}<|audio_1|>{speech_prompt}{prompt_suffix}{assistant_prompt}'
print(f'>>> Prompt\n{prompt}')

# # Downlowd and open audio file
headers = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
}

resp = requests.get(audio_url, headers=headers, stream=True, timeout=60)
resp.raise_for_status()

audio, samplerate = sf.read(io.BytesIO(resp.content))

max_sec = 1
max_len = int(samplerate * max_sec)
audio = audio[:max_len]

# Process with the model
inputs = processor(text=prompt, audios=[(audio, samplerate)], return_tensors='pt').to(model.device, dtype=model.dtype)

with torch.inference_mode():
  generate_ids = model.generate(
      **inputs,
      max_new_tokens=128,
      use_cache=False,
      num_logits_to_keep=1,
      generation_config=generation_config,
  )

generate_ids = generate_ids[:, inputs['input_ids'].shape[1]:]
response = processor.batch_decode(
    generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
)[0]
print(f'>>> Response\n{response}')