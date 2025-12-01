from transformers import pipeline
import torch

pipe = pipline(
    "image-text-to-text",
    model="google/gemma-3-12b-it",
    torch_dtype=torch.bfloat16,
    device="cuda"
)

pipe()
