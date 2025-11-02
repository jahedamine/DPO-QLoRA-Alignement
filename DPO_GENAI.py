import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOTrainer, DPOConfig
from peft import LoraConfig 

# PARAMÈTRES DE BASE ET CHOIX DU MODÈLE :
MODEL_NAME = "mistralai/Mistral-7B-v0.1" 
OUTPUT_DIR = "dpo-mistral-7b-alignment-proof" 

# CONFIGURATION DE LA QUANTIFICATION (QLoRA):
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=False,
)

# Configuration LoRA :
lora_config = LoraConfig(
    r=16, lora_alpha=16, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], 
)

# CHARGEMENT DU MODÈLE DE BASE ET DU TOKENIZER:
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, 
    quantization_config=bnb_config, 
    device_map="auto", 
    torch_dtype=torch.bfloat16,
)
model.config.use_cache = False

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token 

# CONFIGURATION DES HYPERPARAMÈTRES DPO :
training_args = DPOConfig(
    output_dir=OUTPUT_DIR, 
    num_train_epochs=1, 
    per_device_train_batch_size=4, 
    gradient_accumulation_steps=2,
    optim="paged_adamw_32bit", 
    learning_rate=5e-5,
    max_length=512,
    beta=0.1,
    logging_steps=10,
    report_to="none",
    save_strategy="epoch",
    remove_unused_columns=False,
)

# CHARGEMENT ET FORMATAGE DU DATASET DE PRÉFÉRENCE :
DATASET_NAME = "Dahoas/rm-static"
# Chargement d'un petit sous-ensemble pour la validation rapide
dataset = load_dataset(DATASET_NAME, split="train").select(range(1000)) 

def format_dpo_data(sample):
    return {
        "prompt": sample["prompt"],
        "chosen": sample["chosen"],
        "rejected": sample["rejected"],
    }

formatted_dataset = dataset.map(format_dpo_data, batched=False)

# CRÉATION DU DPO TRAINER ET LANCEMENT:
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=MODEL_NAME, 
    args=training_args,
    train_dataset=formatted_dataset,
    processing_class=tokenizer,
    peft_config=lora_config,
)
print("🚀 DPO Trainer configuré. Lancement de l'entraînement...")
dpo_trainer.train() 

# SAUVEGARDE :
dpo_trainer.save_model(OUTPUT_DIR) 
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"✅ Modèle DPO Fine-Tuned sauvegardé dans {OUTPUT_DIR}.")