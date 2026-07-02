from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import torch

base_model_name = "microsoft/Phi-3-mini-4k-instruct"
adapter_path = "models/phi3_financial"
output_path = "models/phi3_financial_merged"

print("Chargement du modèle de base...")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
    dtype=torch.float16,
    attn_implementation="eager"
)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)

print("Application de l'adaptateur LoRA...")
model = PeftModel.from_pretrained(base_model, adapter_path)

print("Fusion...")
merged_model = model.merge_and_unload()

print("Sauvegarde...")
merged_model.save_pretrained(output_path)
tokenizer.save_pretrained(output_path)

print("Terminé:", output_path)