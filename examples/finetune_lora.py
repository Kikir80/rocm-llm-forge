#!/usr/bin/env python3
"""
LoRA fine-tuning example for AMD Instinct GPUs.
Demonstrates parameter-efficient fine-tuning using ROCm.
"""

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset


def create_sample_dataset():
    """Create a sample dataset for fine-tuning."""
    data = [
        {
            "instruction": "What is AMD ROCm?",
            "response": "AMD ROCm is an open-source GPU compute platform for AMD Instinct accelerators."
        },
        {
            "instruction": "Explain PagedAttention.",
            "response": "PagedAttention is a memory-efficient attention mechanism that uses block-level KV-cache management."
        },
        {
            "instruction": "What are the benefits of MI300X?",
            "response": "The MI300X offers 192GB HBM3 memory, 5.3 TB/s bandwidth, and 2,610 TFLOPS FP8 performance."
        },
        {
            "instruction": "How does tensor parallelism work?",
            "response": "Tensor parallelism splits model layers across multiple GPUs for distributed inference."
        },
    ]
    
    formatted = []
    for item in data:
        text = f"<|user|>\n{item['instruction']}\n<|assistant|>\n{item['response']}"
        formatted.append({"text": text})
    
    return Dataset.from_list(formatted)


def setup_lora(model_name: str = "meta-llama/Llama-3-8B-Instruct"):
    """Setup LoRA configuration for AMD GPU fine-tuning."""
    
    # Load model
    print(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # LoRA configuration
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,                    # LoRA rank
        lora_alpha=32,           # Scaling factor
        lora_dropout=0.1,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        bias="none",
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")
    print(f"Total parameters: {total_params:,}")
    
    return model, tokenizer


def train(model, tokenizer, dataset, output_dir: str = "./lora-output"):
    """Run LoRA fine-tuning on AMD GPU."""
    
    # Training arguments optimized for AMD Instinct
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        weight_decay=0.01,
        warmup_steps=100,
        logging_steps=10,
        save_steps=500,
        fp16=True,  # Use FP16 on AMD GPUs
        optim="adamw_torch",
        max_grad_norm=1.0,
        lr_scheduler_type="cosine",
        report_to="none",
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
    )
    
    # Train
    print("Starting LoRA fine-tuning...")
    trainer.train()
    
    # Save LoRA weights
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"Model saved to {output_dir}")


def main():
    print("=" * 60)
    print("  ROCm-LLM-Forge LoRA Fine-tuning Example")
    print("=" * 60)
    
    # Setup
    model, tokenizer = setup_lora()
    
    # Create dataset
    dataset = create_sample_dataset()
    
    # Tokenize
    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=512,
            padding="max_length",
        )
    
    dataset = dataset.map(tokenize, batched=True)
    
    # Train
    train(model, tokenizer, dataset)
    
    print("\n" + "=" * 60)
    print("  Fine-tuning Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
