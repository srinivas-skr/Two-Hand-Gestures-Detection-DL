# -*- coding: utf-8 -*-
"""
Demo script to display gesture predictions for users
"""

import numpy as np
import pandas as pd
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '-1'

import tensorflow as tf
from gestures import GestureData, GestureModel

# Gesture phase labels
PHASE_LABELS = {
    0: "D - Rest Position",
    1: "P - Preparation",
    2: "S - Stroke",
    3: "H - Hold",
    4: "R - Retraction"
}

PHASE_COLORS = {
    0: "\033[90m",  # Gray
    1: "\033[93m",  # Yellow
    2: "\033[92m",  # Green
    3: "\033[94m",  # Blue
    4: "\033[91m",  # Red
}
RESET = "\033[0m"

def display_predictions(model, data, num_samples=5):
    """Display predictions with colored output"""
    
    print("\n" + "="*60)
    print("    GESTURE PHASE DETECTION - DEMO")
    print("="*60)
    
    # Get test data
    test_x = data.test_x
    test_y = data.test_y
    
    # Make predictions
    predictions = model.model.predict(test_x, verbose=0)
    pred_classes = np.argmax(predictions, axis=-1)
    
    # Calculate overall accuracy
    correct = np.sum(pred_classes == test_y)
    total = test_y.size
    accuracy = correct / total * 100
    
    print(f"\n📊 Overall Test Accuracy: {accuracy:.2f}%")
    print(f"📈 Total Samples: {total}")
    print(f"✅ Correct Predictions: {correct}")
    print(f"❌ Wrong Predictions: {total - correct}")
    
    print("\n" + "-"*60)
    print("GESTURE PHASE LEGEND:")
    print("-"*60)
    for code, label in PHASE_LABELS.items():
        print(f"  {PHASE_COLORS[code]}■{RESET} {label}")
    
    print("\n" + "-"*60)
    print(f"SAMPLE PREDICTIONS (showing {num_samples} sequences):")
    print("-"*60)
    
    # Show sample sequences
    for seq_idx in range(min(num_samples, test_x.shape[1])):
        print(f"\n🔹 Sequence {seq_idx + 1}:")
        
        actual = test_y[:, seq_idx]
        predicted = pred_classes[:, seq_idx]
        
        # Show timeline
        print("  Time:      ", end="")
        for t in range(min(32, len(actual))):
            print(f"{t:3}", end="")
        print()
        
        print("  Actual:    ", end="")
        for t in range(min(32, len(actual))):
            phase = actual[t]
            print(f"{PHASE_COLORS[phase]}{phase:3}{RESET}", end="")
        print()
        
        print("  Predicted: ", end="")
        for t in range(min(32, len(predicted))):
            phase = predicted[t]
            actual_phase = actual[t]
            if phase == actual_phase:
                print(f"{PHASE_COLORS[phase]}{phase:3}{RESET}", end="")
            else:
                print(f"\033[41m{phase:3}{RESET}", end="")  # Red background for errors
        print()
        
        # Sequence accuracy
        seq_correct = np.sum(actual == predicted)
        seq_acc = seq_correct / len(actual) * 100
        print(f"  Accuracy: {seq_acc:.1f}% ({seq_correct}/{len(actual)} correct)")

    print("\n" + "="*60)
    print("    Demo Complete!")
    print("="*60 + "\n")


def display_simple_predictions(model, data, num_samples=3):
    """Simple text-based display without color codes"""
    
    print("\n" + "="*60)
    print("    GESTURE PHASE DETECTION - DEMO")
    print("="*60)
    
    test_x = data.test_x
    test_y = data.test_y
    
    predictions = model.model.predict(test_x, verbose=0)
    pred_classes = np.argmax(predictions, axis=-1)
    
    correct = np.sum(pred_classes == test_y)
    total = test_y.size
    accuracy = correct / total * 100
    
    print(f"\nOverall Test Accuracy: {accuracy:.2f}%")
    print(f"Total Samples: {total}")
    print(f"Correct: {correct} | Wrong: {total - correct}")
    
    print("\nGesture Phases:")
    for code, label in PHASE_LABELS.items():
        print(f"  [{code}] {label}")
    
    print("\n" + "-"*60)
    print("Sample Predictions:")
    print("-"*60)
    
    for seq_idx in range(min(num_samples, test_x.shape[1])):
        print(f"\nSequence {seq_idx + 1}:")
        
        actual = test_y[:, seq_idx]
        predicted = pred_classes[:, seq_idx]
        
        print("  Actual:    [" + " ".join(str(a) for a in actual) + "]")
        print("  Predicted: [" + " ".join(str(p) for p in predicted) + "]")
        
        # Mark matches
        matches = ["✓" if a == p else "✗" for a, p in zip(actual, predicted)]
        print("  Match:     [" + " ".join(matches) + "]")
        
        seq_acc = np.sum(actual == predicted) / len(actual) * 100
        print(f"  Sequence Accuracy: {seq_acc:.1f}%")
    
    print("\n" + "="*60 + "\n")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Demo: Display gesture predictions")
    parser.add_argument('--model', default="lstm", help="Model type")
    parser.add_argument('--size', default=32, type=int, help="Model size")
    parser.add_argument('--samples', default=5, type=int, help="Number of sample sequences to show")
    parser.add_argument('--simple', action='store_true', help="Use simple display (no colors)")
    args = parser.parse_args()
    
    print("Loading data...")
    data = GestureData()
    
    print("Loading model...")
    model = GestureModel(model_type=args.model, model_size=args.size)
    
    # Try to load saved weights
    weights_path = f"results/gesture/{args.model}_{args.size}_best.weights.h5"
    if os.path.exists(weights_path):
        print(f"Loading saved weights from {weights_path}")
        model.model.load_weights(weights_path)
    else:
        print("No saved weights found. Training for 50 epochs...")
        model.fit(data, epochs=50, log_period=10)
    
    # Display predictions
    if args.simple:
        display_simple_predictions(model, data, num_samples=args.samples)
    else:
        display_predictions(model, data, num_samples=args.samples)
