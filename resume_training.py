#!/usr/bin/env python3
"""
Resume HARPO-MT v2 Training from Checkpoint

Usage:
    # Resume from SFT checkpoint (skip SFT, run CHARM → STAR → MAVEN)
    python resume_training.py --checkpoint ./harpo_qwen3B_output/checkpoints/sft_final \
        --sft sft_data.json --pref preference_data.json --output ./harpo_qwen3B_output \
        --skip-stages sft

    # If CHARM OOMs, reduce batch size:
    python resume_training.py --checkpoint ./harpo_qwen3B_output/checkpoints/sft_final \
        --sft sft_data.json --pref preference_data.json --output ./harpo_qwen3B_output \
        --skip-stages sft --charm-batch-size 2
"""

import os
import json
import argparse
import torch

os.environ["TOKENIZERS_PARALLELISM"] = "false"


def main():
    parser = argparse.ArgumentParser(description="Resume HARPO-MT v2 Training")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint to resume from")
    parser.add_argument("--sft", required=True, help="Path to SFT data JSON")
    parser.add_argument("--pref", required=True, help="Path to preference data JSON")
    parser.add_argument("--output", default="./harpo_output", help="Output directory")
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="Base model name")
    parser.add_argument("--skip-stages", nargs="+", default=[], 
                       choices=["sft", "charm", "star", "maven"],
                       help="Stages to skip (already completed)")
    parser.add_argument("--device", default=None, help="Device")
    parser.add_argument("--charm-batch-size", type=int, default=None,
                       help="Override batch size for CHARM stage (reduce if OOM)")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("HARPO-MT v2: Resume Training")
    print("=" * 70)
    
    from config import ModelConfig, TrainingConfig
    from model import HARPOMTv2
    from training import (
        HARPOMTv2Trainer, SFTDataset, PreferenceDataset, STARDataset,
        GPU_CONFIG_AVAILABLE
    )
    
    if GPU_CONFIG_AVAILABLE:
        from gpu_config import detect_gpu_config, print_gpu_memory_usage
        gpu_config = detect_gpu_config()
        device = gpu_config.device
        
        # Override batch size for CHARM if specified
        if args.charm_batch_size:
            gpu_config.optimal_batch_size = args.charm_batch_size
            print(f"  Overriding batch size to {args.charm_batch_size}")
    else:
        gpu_config = None
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Device: {device}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Skipping stages: {args.skip_stages}")
    
    # Initialize model
    model_config = ModelConfig(model_name=args.model)
    training_config = TrainingConfig(output_dir=args.output)
    
    if gpu_config:
        training_config.batch_size = gpu_config.optimal_batch_size
        training_config.gradient_accumulation_steps = gpu_config.gradient_accumulation_steps
        if gpu_config.use_bf16:
            training_config.bf16 = True
    
    print("\nLoading model...")
    model = HARPOMTv2(model_config, training_config)
    model.load_base_model(device)
    
    # Load checkpoint
    print(f"\nLoading checkpoint from: {args.checkpoint}")
    trainer = HARPOMTv2Trainer(model, training_config, device, gpu_config)
    trainer.load_checkpoint(args.checkpoint)
    print("✓ Checkpoint loaded successfully")
    
    # Load data
    print("\nLoading training data...")
    with open(args.sft) as f:
        sft_data = json.load(f)
    
    with open(args.pref) as f:
        preference_data = json.load(f)
    
    train_sft = sft_data[:int(len(sft_data) * 0.9)]
    eval_sft = sft_data[int(len(sft_data) * 0.9):]
    train_pref = preference_data[:int(len(preference_data) * 0.9)] if preference_data else []
    
    print(f"SFT samples: {len(train_sft)} train, {len(eval_sft)} eval")
    print(f"Preference pairs: {len(train_pref)}")
    
    # Create datasets
    train_sft_dataset = SFTDataset(train_sft, model.tokenizer, training_config.max_seq_length)
    eval_sft_dataset = SFTDataset(eval_sft, model.tokenizer, training_config.max_seq_length)
    train_pref_dataset = PreferenceDataset(train_pref, model.tokenizer, training_config.max_seq_length) if train_pref else None
    train_star_dataset = STARDataset(train_sft, model.tokenizer, training_config.max_seq_length)
    
    if GPU_CONFIG_AVAILABLE and torch.cuda.is_available():
        print("\nGPU memory before training:")
        print_gpu_memory_usage()
    
    # Run stages (skip completed ones)
    if "sft" not in args.skip_stages:
        trainer.train_sft(train_sft_dataset, eval_sft_dataset)
    else:
        print("\n✓ Skipping Stage 1: SFT (already completed)")
    
    if "charm" not in args.skip_stages and train_pref_dataset:
        trainer.train_charm(train_pref_dataset)
    else:
        print("\n✓ Skipping Stage 2: CHARM")
    
    if "star" not in args.skip_stages:
        trainer.train_star(train_star_dataset)
    else:
        print("\n✓ Skipping Stage 3: STAR")
    
    if "maven" not in args.skip_stages:
        trainer.train_maven(train_sft_dataset)
    else:
        print("\n✓ Skipping Stage 4: MAVEN")
    
    trainer.save_checkpoint("final")
    
    print("\n" + "=" * 70)
    print("Training Complete!")
    print("=" * 70)
    print(f"Checkpoints saved to: {args.output}/checkpoints/")


if __name__ == "__main__":
    main()