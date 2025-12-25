#!/usr/bin/env python3
"""
HARPO-MT v2: Hierarchical Agentic Reasoning with Preference Optimization
         for Multimodal Tool-augmented Recommendations

Main entry point for training, evaluation, and inference.

Novel Contributions:
1. STAR: Structured Tree-of-Thought Agentic Reasoning
2. CHARM: Contrastive Hierarchical Alignment with Reward Marginalization
3. BRIDGE: Bidirectional Reasoning-Informed Domain-Generalized Embeddings
4. MAVEN: Multi-Agent Virtual Environment for Recommendations

Primary Objective: RECOMMENDATION QUALITY (not just tool accuracy)
"""

import argparse
import json
import os
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="HARPO-MT v2: Publication-Ready Recommendation System"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Prepare data command
    prepare_parser = subparsers.add_parser("prepare", help="Prepare training data")
    prepare_parser.add_argument("--input", "-i", required=True, help="Input conversation JSON")
    prepare_parser.add_argument("--output", "-o", default="./data", help="Output directory")
    prepare_parser.add_argument("--api-key", help="OpenAI API key for preference generation")
    prepare_parser.add_argument("--no-preferences", action="store_true", 
                                help="Skip preference pair generation")
    
    # Train command
    train_parser = subparsers.add_parser("train", help="Run training pipeline")
    train_parser.add_argument("--sft-data", required=True, help="SFT data JSON")
    train_parser.add_argument("--pref-data", required=True, help="Preference data JSON")
    train_parser.add_argument("--output", "-o", default="./outputs", help="Output directory")
    train_parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct", help="Base model")
    train_parser.add_argument("--device", default=None, help="Device (auto-detect if not set)")
    train_parser.add_argument("--skip", nargs="*", default=[], 
                              help="Stages to skip: sft, charm, star, maven")
    
    # Evaluate command
    eval_parser = subparsers.add_parser("evaluate", help="Evaluate model")
    eval_parser.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    eval_parser.add_argument("--test-data", required=True, help="Test data JSON")
    eval_parser.add_argument("--pref-data", help="Preference test data (optional)")
    eval_parser.add_argument("--output", "-o", default="./results", help="Results output")
    eval_parser.add_argument("--device", default=None, help="Device")
    
    # Chat command
    chat_parser = subparsers.add_parser("chat", help="Interactive chat")
    chat_parser.add_argument("--checkpoint", required=True, help="Checkpoint directory")
    chat_parser.add_argument("--device", default=None, help="Device")
    
    # Quick start command
    quick_parser = subparsers.add_parser("quick", help="Quick start with your data")
    quick_parser.add_argument("--input", "-i", required=True, help="Your conversation JSON")
    quick_parser.add_argument("--output", "-o", default="./harpo_output", help="Output directory")
    quick_parser.add_argument("--api-key", help="OpenAI API key")
    quick_parser.add_argument("--device", default=None, help="Device")
    quick_parser.add_argument("--epochs", type=int, default=2, help="Training epochs per stage")
    
    args = parser.parse_args()
    
    if args.command == "prepare":
        run_prepare(args)
    elif args.command == "train":
        run_train(args)
    elif args.command == "evaluate":
        run_evaluate(args)
    elif args.command == "chat":
        run_chat(args)
    elif args.command == "quick":
        run_quick_start(args)
    else:
        parser.print_help()


def run_prepare(args):
    """Prepare training data from conversations"""
    from data_generation import DatasetLoader, prepare_training_data, LLMClient
    from config import Conversation
    
    print("=" * 60)
    print("HARPO-MT v2: Data Preparation")
    print("=" * 60)
    
    # Load conversations
    print(f"\nLoading conversations from: {args.input}")
    with open(args.input) as f:
        raw_data = json.load(f)
    
    # Initialize LLM client if API key provided
    llm_client = None
    if args.api_key and not args.no_preferences:
        llm_client = LLMClient(api_key=args.api_key)
        print("Using GPT-4o-mini for preference generation")
    
    # Load and convert
    loader = DatasetLoader(llm_client)
    conversations = loader.load_your_format(raw_data)
    
    print(f"Loaded {len(conversations)} conversations")
    
    # Prepare training data
    result = prepare_training_data(
        conversations=conversations,
        llm_client=llm_client,
        output_path=args.output,
        generate_preferences=not args.no_preferences
    )
    
    print(f"\nData saved to: {args.output}")
    print(f"  - sft_data.json: {result['stats']['num_sft_examples']} examples")
    print(f"  - preference_data.json: {result['stats']['num_preference_pairs']} pairs")


def run_train(args):
    """Run full training pipeline"""
    from training import run_full_training
    
    model, trainer = run_full_training(
        sft_data_path=args.sft_data,
        preference_data_path=args.pref_data,
        model_name=args.model,
        output_dir=args.output,
        device=args.device,
        skip_stages=args.skip
    )
    
    print(f"\nTraining complete! Checkpoints saved to: {args.output}/checkpoints/")


def run_evaluate(args):
    """Evaluate trained model"""
    import torch
    from model import HARPOMTv2
    from evaluation import HARPOMTv2Evaluator
    from config import ModelConfig, TrainingConfig
    
    print("=" * 60)
    print("HARPO-MT v2: Evaluation")
    print("=" * 60)
    
    # Auto-detect device
    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    print(f"Device: {device}")
    
    # Load model
    print("\nLoading model...")
    model_config = ModelConfig()
    training_config = TrainingConfig()
    
    model = HARPOMTv2(model_config, training_config)
    model.load_base_model(device)
    
    # Load checkpoint
    from training import HARPOMTv2Trainer
    trainer = HARPOMTv2Trainer(model, training_config, device)
    trainer.load_checkpoint(args.checkpoint)
    
    # Load test data
    with open(args.test_data) as f:
        test_data = json.load(f)
    
    pref_data = []
    if args.pref_data:
        with open(args.pref_data) as f:
            pref_data = json.load(f)
    
    # Run evaluation
    evaluator = HARPOMTv2Evaluator(model, device)
    results = evaluator.run_full_evaluation(test_data, pref_data)
    
    # Save results
    os.makedirs(args.output, exist_ok=True)
    results_path = os.path.join(args.output, "evaluation_results.json")
    
    from dataclasses import asdict
    with open(results_path, "w") as f:
        json.dump(asdict(results), f, indent=2)
    
    print(f"\nResults saved to: {results_path}")


def run_chat(args):
    """Interactive chat with trained model"""
    import torch
    from model import HARPOMTv2
    from config import ModelConfig, TrainingConfig, Domain, SPECIAL_TOKENS
    
    print("=" * 60)
    print("HARPO-MT v2: Interactive Chat")
    print("=" * 60)
    
    # Auto-detect device
    device = args.device
    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    print(f"Device: {device}")
    
    # Load model
    print("\nLoading model...")
    model_config = ModelConfig()
    training_config = TrainingConfig()
    
    model = HARPOMTv2(model_config, training_config)
    model.load_base_model(device)
    
    # Load checkpoint
    from training import HARPOMTv2Trainer
    trainer = HARPOMTv2Trainer(model, training_config, device)
    trainer.load_checkpoint(args.checkpoint)
    
    model.eval()
    
    print("\nReady! Type your message (or 'quit' to exit)")
    print("-" * 40)
    
    history = []
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
            
            if user_input.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            # Build prompt - FIXED: Match training format exactly!
            # Training format: "<|domain:X|>\n\n" + conversation + "\nAssistant: "
            history.append(f"User: {user_input}")
            prompt = "<|domain:general|>\n\n" + "\n".join(history[-6:]) + "\nAssistant: "
            
            # Generate
            inputs = model.tokenizer(
                prompt, return_tensors="pt", 
                max_length=512, truncation=True
            ).to(device)
            
            with torch.no_grad():
                # FIXED: Better generation parameters
                outputs = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=256,
                    temperature=0.3,  # Lower for focused output
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    repetition_penalty=1.2,
                    no_repeat_ngram_size=3,
                )
            
            response = model.tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()
            
            # Clean up response
            if "\nUser:" in response:
                response = response.split("\nUser:")[0].strip()
            
            print(f"\nAssistant: {response}")
            history.append(f"Assistant: {response}")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def run_quick_start(args):
    """Quick start: prepare data and train in one go"""
    import torch
    from pathlib import Path
    
    print("=" * 70)
    print("HARPO-MT v2: Quick Start Pipeline")
    print("=" * 70)
    
    output_dir = Path(args.output)
    data_dir = output_dir / "data"
    
    # Step 1: Prepare data
    print("\n[1/2] Preparing training data...")
    
    from data_generation import DatasetLoader, prepare_training_data, LLMClient
    
    with open(args.input) as f:
        raw_data = json.load(f)
    
    llm_client = LLMClient(api_key=args.api_key) if args.api_key else None
    
    loader = DatasetLoader(llm_client)
    conversations = loader.load_your_format(raw_data)
    
    result = prepare_training_data(
        conversations=conversations,
        llm_client=llm_client,
        output_path=str(data_dir),
        generate_preferences=llm_client is not None
    )
    
    # Step 2: Train
    print("\n[2/2] Training model...")
    
    from config import TrainingConfig
    from training import run_full_training
    
    # Adjust epochs
    sft_path = str(data_dir / "sft_data.json")
    pref_path = str(data_dir / "preference_data.json")
    
    model, trainer = run_full_training(
        sft_data_path=sft_path,
        preference_data_path=pref_path,
        output_dir=str(output_dir / "model"),
        device=args.device
    )
    
    print("\n" + "=" * 70)
    print("Quick Start Complete!")
    print("=" * 70)
    print(f"Data: {data_dir}")
    print(f"Model: {output_dir / 'model'}")
    print(f"\nTo chat: python main.py chat --checkpoint {output_dir / 'model' / 'checkpoints' / 'final'}")


if __name__ == "__main__":
    main()