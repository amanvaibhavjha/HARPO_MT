#!/usr/bin/env python3
"""
HARPO-MT v2: Optimized Training Script for Publication

This script is optimized for:
- 2x A100 80GB GPUs
- DeepSeek-R1-Distill-Qwen-7B (strong reasoning capability)
- HuggingFace Accelerate for efficient multi-GPU training
- Flash Attention 2 for 2-3x speedup (if installed)
- BF16 mixed precision

Expected training time: ~2-3 hours (instead of ~10 hours)

Usage:
    # With Accelerate for multi-GPU (RECOMMENDED)
    accelerate launch train_optimized.py --sft sft_data.json --pref preference_data.json

    # Skip stages if resuming
    accelerate launch train_optimized.py --sft sft_data.json --pref preference_data.json --skip-stages sft
"""

import argparse
import json
import os
import sys
from datetime import datetime

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# CRITICAL FIX: Disable torch dynamo/compile BEFORE importing torch
# This prevents "Unsupported method call Logger.set_runtime_stats_and_log" error with DDP
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["TORCHDYNAMO_DISABLE"] = "1"

# CRITICAL FIX: Enable offline mode for HuggingFace
# This is essential for GPU nodes without internet access
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def main():
    parser = argparse.ArgumentParser(description="HARPO-MT v2 Optimized Training")
    parser.add_argument("--sft", default="sft_data.json", help="SFT data path")
    parser.add_argument("--pref", default="preference_data.json", help="Preference data path")
    parser.add_argument("--output", default="./harpo_deepseek_output", help="Output directory")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B", 
                        help="Model name")
    parser.add_argument("--skip-stages", nargs="*", default=[], 
                        help="Stages to skip: sft, charm, star, maven")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint (e.g., 'sft_final', 'charm_final')")
    parser.add_argument("--test-split", type=float, default=0.1, help="Test split ratio")
    parser.add_argument("--validate-only", action="store_true", help="Only validate data")
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("HARPO-MT v2: Publication-Ready Training")
    print("=" * 70)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {args.model}")
    
    # Check GPU
    import torch
    
    # Disable dynamo after torch import as well (belt and suspenders)
    torch._dynamo.config.suppress_errors = True
    try:
        torch._dynamo.disable()
    except:
        pass
    
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        for i in range(num_gpus):
            name = torch.cuda.get_device_name(i)
            mem = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"GPU {i}: {name} ({mem:.1f} GB)")
    else:
        print("WARNING: No CUDA GPU detected!")
    
    # Step 1: Validate data
    print("\n[Step 1] Validating data...")
    
    if not os.path.exists(args.sft):
        print(f"ERROR: SFT data not found: {args.sft}")
        sys.exit(1)
    if not os.path.exists(args.pref):
        print(f"ERROR: Preference data not found: {args.pref}")
        sys.exit(1)
    
    with open(args.sft) as f:
        sft_data = json.load(f)
    with open(args.pref) as f:
        pref_data = json.load(f)
    
    print(f"  ✓ SFT data: {len(sft_data)} examples")
    print(f"  ✓ Preference data: {len(pref_data)} pairs")
    
    # Validate format
    required_sft = ["input", "output", "vtos"]
    required_pref = ["context", "chosen", "rejected", "hierarchical_rewards"]
    
    if not all(k in sft_data[0] for k in required_sft):
        print(f"ERROR: SFT data missing fields. Required: {required_sft}")
        sys.exit(1)
    if pref_data and not all(k in pref_data[0] for k in required_pref):
        print(f"ERROR: Preference data missing fields. Required: {required_pref}")
        sys.exit(1)
    
    print("  ✓ Data format validated")
    
    if args.validate_only:
        print("\nValidation complete!")
        sys.exit(0)
    
    # Step 2: Prepare splits
    print("\n[Step 2] Preparing data splits...")
    os.makedirs(args.output, exist_ok=True)
    
    n_sft = len(sft_data)
    n_pref = len(pref_data)
    
    test_size_sft = int(n_sft * args.test_split)
    test_size_pref = int(n_pref * args.test_split)
    
    train_sft = sft_data[:-test_size_sft] if test_size_sft > 0 else sft_data
    test_sft = sft_data[-test_size_sft:] if test_size_sft > 0 else []
    
    train_pref = pref_data[:-test_size_pref] if test_size_pref > 0 else pref_data
    test_pref = pref_data[-test_size_pref:] if test_size_pref > 0 else []
    
    print(f"  SFT: {len(train_sft)} train, {len(test_sft)} test")
    print(f"  Preference: {len(train_pref)} train, {len(test_pref)} test")
    
    # Save splits
    train_sft_path = os.path.join(args.output, "train_sft.json")
    test_sft_path = os.path.join(args.output, "test_sft.json")
    train_pref_path = os.path.join(args.output, "train_pref.json")
    test_pref_path = os.path.join(args.output, "test_pref.json")
    
    with open(train_sft_path, "w") as f:
        json.dump(train_sft, f)
    with open(test_sft_path, "w") as f:
        json.dump(test_sft, f)
    with open(train_pref_path, "w") as f:
        json.dump(train_pref, f)
    with open(test_pref_path, "w") as f:
        json.dump(test_pref, f)
    
    # Step 3: Training
    print("\n[Step 3] Starting training...")
    
    from training import run_full_training
    
    # When using accelerate launch, don't pass gpu_config
    # run_full_training will set gpu_config=None when Accelerate is active
    # This prevents conflict between Accelerate and DataParallel
    gpu_config = None
    try:
        from gpu_config import detect_gpu_config
        gpu_config = detect_gpu_config()
    except ImportError:
        print("Note: gpu_config not found, using defaults")
    
    # Handle resume - automatically skip completed stages
    skip_stages = list(args.skip_stages) if args.skip_stages else []
    resume_checkpoint = None
    model_path = args.model  # Default to command line arg
    
    if args.resume:
        resume_checkpoint = os.path.join(args.output, "checkpoints", args.resume)
        if os.path.exists(resume_checkpoint):
            print(f"✓ Will resume from checkpoint: {resume_checkpoint}")
            
            # CRITICAL: Use the checkpoint's base_model for offline loading
            checkpoint_model_path = os.path.join(resume_checkpoint, "base_model")
            if os.path.exists(checkpoint_model_path):
                # Only override if user didn't explicitly specify a different local model
                if args.model == "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B":
                    model_path = checkpoint_model_path
                    print(f"  → Using model from checkpoint: {model_path}")
            
            # Auto-skip stages based on checkpoint name
            if "sft" in args.resume and "sft" not in skip_stages:
                skip_stages.append("sft")
                print("  → Auto-skipping SFT stage (already completed)")
            if "charm" in args.resume:
                if "sft" not in skip_stages:
                    skip_stages.append("sft")
                if "charm" not in skip_stages:
                    skip_stages.append("charm")
                print("  → Auto-skipping SFT and CHARM stages (already completed)")
            if "star" in args.resume:
                for stage in ["sft", "charm", "star"]:
                    if stage not in skip_stages:
                        skip_stages.append(stage)
                print("  → Auto-skipping SFT, CHARM, and STAR stages (already completed)")
        else:
            print(f"⚠ Checkpoint not found: {resume_checkpoint}")
            print(f"  Available checkpoints in {os.path.join(args.output, 'checkpoints')}:")
            ckpt_dir = os.path.join(args.output, "checkpoints")
            if os.path.exists(ckpt_dir):
                for ckpt in os.listdir(ckpt_dir):
                    print(f"    - {ckpt}")
            resume_checkpoint = None
    
    model, trainer = run_full_training(
        sft_data_path=train_sft_path,
        preference_data_path=train_pref_path,
        model_name=model_path,  # Use the resolved model path
        output_dir=args.output,
        skip_stages=skip_stages,
        gpu_config=gpu_config,
        use_accelerate=True,  # Use Accelerate for efficient multi-GPU
        resume_checkpoint=resume_checkpoint  # Pass resume checkpoint
    )
    
    # Step 4: Evaluation
    print("\n[Step 4] Final Evaluation...")
    
    # Get the actual model (unwrap if needed)
    actual_model = model
    if hasattr(model, 'module'):
        actual_model = model.module
    
    from evaluation import HARPOMTv2Evaluator
    
    eval_cache_dir = os.path.join(args.output, "eval_cache")
    os.makedirs(eval_cache_dir, exist_ok=True)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    evaluator = HARPOMTv2Evaluator(actual_model, device)
    
    results = evaluator.run_full_evaluation(
        test_sft, test_pref,
        max_samples=100,
        cache_dir=eval_cache_dir
    )
    
    # Save results
    results_path = os.path.join(args.output, "evaluation_results.json")
    
    def serialize_for_json(obj):
        if hasattr(obj, 'value'):
            return obj.value
        elif hasattr(obj, '__dict__'):
            return {k: serialize_for_json(v) for k, v in obj.__dict__.items()}
        elif isinstance(obj, dict):
            return {k: serialize_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [serialize_for_json(item) for item in obj]
        else:
            return obj
    
    from dataclasses import asdict
    with open(results_path, "w") as f:
        json.dump(serialize_for_json(asdict(results)), f, indent=2)
    
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE!")
    print("=" * 70)
    print(f"Output: {args.output}")
    print(f"Checkpoints: {args.output}/checkpoints/")
    print(f"Results: {results_path}")
    print(f"\nTo chat:")
    print(f"  python main.py chat --checkpoint {args.output}/checkpoints/final")


if __name__ == "__main__":
    main()