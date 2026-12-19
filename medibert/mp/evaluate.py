from transformers import EvalPrediction
import numpy as np

def compute_metrics(p: EvalPrediction):
    """Calculate F1 and exact match metrics"""
    start_logits, end_logits = p.predictions
    start_positions = p.label_ids[0]
    end_positions = p.label_ids[1]
    
    # Get predicted spans
    pred_starts = np.argmax(start_logits, axis=1)
    pred_ends = np.argmax(end_logits, axis=1)
    
    # Calculate exact matches
    exact_matches = np.logical_and(
        pred_starts == start_positions,
        pred_ends == end_positions
    ).mean()
    
    # Calculate F1 scores
    f1_scores = []
    for i in range(len(pred_starts)):
        pred_span = set(range(pred_starts[i], pred_ends[i]+1))
        true_span = set(range(start_positions[i], end_positions[i]+1))
        
        overlap = len(pred_span & true_span)
        precision = overlap / len(pred_span) if pred_span else 0
        recall = overlap / len(true_span) if true_span else 0
        f1 = 2 * (precision * recall) / (precision + recall + 1e-20)
        f1_scores.append(f1)
    
    return {
        "exact_match": exact_matches,
        "f1": np.mean(f1_scores)
    }

