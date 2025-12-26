#!/usr/bin/env python3
import json
import argparse
import os


def extract_stats(json_file, incorrect_threshold=3):
    if not os.path.exists(json_file):
        raise FileNotFoundError(f"File not found: {json_file}")
    
    score_sum = 0
    count = 0
    incorrect_samples = []
    all_samples = []
    
    with open(json_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                line = line.replace('NaN', 'null').replace('Infinity', 'null').replace('-Infinity', 'null')
                sample = json.loads(line)
                
                if 'score' not in sample:
                    print(f"Warning: 'score' key not found in sample, skipping")
                    continue
                
                count += 1
                score = int(sample['score'])
                score_sum += score
                
                all_samples.append(sample)
                
                if score < incorrect_threshold:
                    incorrect_samples.append(sample)
                    
            except json.JSONDecodeError as e:
                print(f"Warning: Failed to parse line: {line[:100]}... Error: {e}")
                continue
            except (KeyError, ValueError, TypeError) as e:
                print(f"Warning: Error processing sample: {e}")
                continue
    
    average_score = score_sum / count if count > 0 else 0
    
    print("=" * 60)
    print(f"Statistics from: {json_file}")
    print("=" * 60)
    print(f"Average score for correctness: {average_score:.4f}")
    print(f"Total samples: {count}")
    print(f"Incorrect samples (score < {incorrect_threshold}): {len(incorrect_samples)}")
    print(f"Correct samples (score >= {incorrect_threshold}): {count - len(incorrect_samples)}")
    print(f"Accuracy: {(count - len(incorrect_samples)) / count * 100:.2f}%" if count > 0 else "N/A")
    print("=" * 60)
    
    if count > 0:
        score_distribution = {}
        for sample in all_samples:
            score = int(sample['score'])
            score_distribution[score] = score_distribution.get(score, 0) + 1
        
        print("\nScore distribution:")
        for score in sorted(score_distribution.keys()):
            count_for_score = score_distribution[score]
            percentage = count_for_score / count * 100
            print(f"  Score {score}: {count_for_score} samples ({percentage:.2f}%)")
    
    return {
        'average_score': average_score,
        'total_samples': count,
        'incorrect_samples': len(incorrect_samples),
        'correct_samples': count - len(incorrect_samples),
        'accuracy': (count - len(incorrect_samples)) / count * 100 if count > 0 else 0
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract statistics from all_samples_with_scores.json")
    parser.add_argument("json_file", help="Path to all_samples_with_scores.json file")
    parser.add_argument("--incorrect-threshold", type=int, default=3,
                       help="Score threshold for considering a sample as incorrect (default: 3)")
    
    args = parser.parse_args()
    
    try:
        extract_stats(args.json_file, args.incorrect_threshold)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)

