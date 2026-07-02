#!/usr/bin/env python3
"""
Medical AI Assistant Training Script (Mission R&D)
"""

import torch
import json
import os
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    TrainingArguments, Trainer, DataCollatorForLanguageModeling,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from datasets import Dataset

class MedicalModelTrainer:
    def __init__(self, model_name="microsoft/Phi-3-mini-4k-instruct", dataset_path="../medical_dataset/train.jsonl"):
        self.model_name = model_name
        self.dataset_path = dataset_path
        self.tokenizer = None
        self.model = None
        
    def setup_model(self):
        print(f"🤖 Loading model: {self.model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        
        if torch.cuda.is_available():
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            print("🔧 4-bit quantization enabled")
        else:
            quantization_config = None
            print("💻 Running in CPU mode")
            
        model_kwargs = {
            "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
            "trust_remote_code": True,
            "low_cpu_mem_usage": True,
        }
        
        if quantization_config:
            model_kwargs["quantization_config"] = quantization_config
            model_kwargs["device_map"] = "auto"
        
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        
        if not quantization_config and torch.cuda.is_available():
            self.model = self.model.cuda()
        
        if len(self.tokenizer) > self.model.config.vocab_size:
            self.model.resize_token_embeddings(len(self.tokenizer))
        
        if quantization_config:
            self.model = prepare_model_for_kbit_training(self.model)
        
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["qkv_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        self.model = get_peft_model(self.model, lora_config)
        print(f"✅ Model ready with {self.model.num_parameters()} trainable parameters")
        
    def load_training_data(self):
        print(f"📂 Loading dataset: {self.dataset_path}")
        
        if not os.path.exists(self.dataset_path):
            print(f"❌ Dataset file not found: {self.dataset_path}")
            exit(1)
        
        try:
            # FIX 1: Lecture ligne par ligne pour le format .jsonl
            dataset = []
            with open(self.dataset_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        dataset.append(json.loads(line))
            
            print(f"✅ Loaded {len(dataset)} training examples")
            
            training_texts = []
            for item in dataset:
                # FIX 2: Mapping sur les colonnes 'Patient' et 'Doctor'
                if 'Patient' in item and 'Doctor' in item:
                    text = f"<|user|>\n{item['Patient']}<|end|>\n<|assistant|>\n{item['Doctor']}<|end|>"
                    training_texts.append({"text": text})
            
            print(f"📊 Prepared {len(training_texts)} training conversations")
            # Pour éviter que l'entraînement ne prenne 10h sur une RTX 4060, on va limiter aux 1000 premiers exemples
            return training_texts[:1000] 
            
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            exit(1)
    
    def prepare_training_dataset(self, texts):
        print("🔧 Tokenizing dataset...")
        def tokenize_function(examples):
            tokenized = self.tokenizer(
                examples["text"],
                truncation=True,
                padding="max_length",
                max_length=512,
                return_tensors="pt"
            )
            tokenized["labels"] = tokenized["input_ids"].clone()
            return tokenized
        
        hf_dataset = Dataset.from_list(texts)
        tokenized_dataset = hf_dataset.map(tokenize_function, batched=True, remove_columns=["text"])
        print(f"✅ Dataset tokenized and ready for training")
        return tokenized_dataset
    
    # FIX 3: Changement du dossier de destination
    def train_model(self, dataset, output_dir="../medical_model_trained", epochs=1):
        print("🚀 Starting model training...")
        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            warmup_steps=50,
            logging_steps=10,
            save_steps=100,
            save_total_limit=1,
            remove_unused_columns=False,
            dataloader_drop_last=True,
            no_cuda=not torch.cuda.is_available(),
            fp16=torch.cuda.is_available(),
        )
        
        data_collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer, mlm=False)
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
            data_collator=data_collator,
        )
        
        print("⏳ Training in progress...")
        trainer.train()
        trainer.save_model()
        print(f"✅ Training completed! Model saved to {output_dir}")
    
    def test_model(self):
        # FIX 4: Questions de test adaptées au domaine médical
        test_prompts = [
            "I have a headache and a mild fever, what should I do?",
            "What are the common symptoms of diabetes?"
        ]
        print("\n🧪 Testing trained model:")
        self.model.eval()
        for prompt in test_prompts:
            print(f"\n👤 Patient: {prompt}")
            try:
                formatted_input = f"<|user|>\n{prompt}<|end|>\n<|assistant|>\n"
                inputs = self.tokenizer(formatted_input, return_tensors="pt", truncation=True, max_length=512)
                if torch.cuda.is_available() and next(self.model.parameters()).is_cuda:
                    inputs = {k: v.cuda() for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.model.generate(
                        input_ids=inputs['input_ids'],
                        attention_mask=inputs.get('attention_mask'),
                        max_new_tokens=150,
                        temperature=0.7,
                        pad_token_id=self.tokenizer.eos_token_id,
                    )
                
                input_length = inputs['input_ids'].shape[1]
                response = self.tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True).replace("<|end|>", "").strip()
                print(f"🤖 Doctor: {response}")
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def run_training(self):
        print("💉 Medical AI Assistant Training (LoRA)")
        print("=" * 50)
        self.setup_model()
        training_texts = self.load_training_data()
        training_dataset = self.prepare_training_dataset(training_texts)
        self.train_model(training_dataset)
        self.test_model()
        print("\n🎉 Mission R&D Completed!")

if __name__ == "__main__":
    trainer = MedicalModelTrainer()
    trainer.run_training()