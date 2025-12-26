"""
Generate h_label with co_objects and sound hallucination using GPT
"""
import json
import argparse
import os
from typing import Optional, List, Dict
from openai import OpenAI
from tqdm import tqdm
import time


def clean_h_label(text: str) -> str:
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return text.replace('\\"', '"').strip()


def generate_h_label_with_gpt(
    label: str,
    co_objects: List[str],
    client: OpenAI,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.8
) -> str:
    co_objects_str = ", ".join(co_objects) if co_objects else "None"
    
    prompt = f"""You are creating a hallucinated version of a video caption that includes:
1. One or two co-occurring objects that should be naturally inserted into the description
2. Sound hallucinations (sounds that are plausible but not in the original)

Given the original caption and a list of co-occurring objects, create a modified caption that:
- Does NOT change the original caption length.
- Naturally incorporates the co-occurring objects into the description (insert them in appropriate places, not just at the end)
- Adds or modifies sounds in a way that changes the scene's meaning but remains plausible
- Keeps the description realistic and coherent
- Change visual details like colors stated in the middle of the caption

Original caption: "{label}"
Co-occurring objects to insert: {co_objects_str}

Generate the hallucinated caption in a single sentencethat naturally integrates the co-occurring objects and includes sound hallucinations, but do not make it longer than the original caption:"""

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature
        )
        
        hallucinated = response.choices[0].message.content.strip()
        hallucinated = clean_h_label(hallucinated)
        return hallucinated
            
    except Exception as e:
        print(f"Error generating h_label: {e}")
        return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--model-name", type=str, default="gpt-4o")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--max-samples", type=int, default=None)
    
    args = parser.parse_args()
    
    if args.api_key is None:
        args.api_key = os.getenv('OPENAI_API_KEY')
    
    if args.api_key is None:
        raise ValueError(
            "API key not provided. Please set OPENAI_API_KEY environment variable "
            "or pass --api_key argument"
        )
    
    client = OpenAI(api_key=args.api_key)
    
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if args.max_samples:
        data = data[:args.max_samples]
    
    updated_data = []
    success_count = 0
    error_count = 0
    
    for idx, sample in enumerate(tqdm(
        data,
        total=len(data),
        desc="Generating h_label",
        ncols=100,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]"
    )):
        label = sample.get("label", "")
        co_objects = sample.get("co_objects", [])
        
        if not label:
            sample["h_label"] = ""
            updated_data.append(sample)
            continue
        
        try:
            h_label = generate_h_label_with_gpt(
                label=label,
                co_objects=co_objects,
                client=client,
                model_name=args.model_name,
                temperature=args.temperature
            )
            
            if h_label:
                sample["h_label"] = h_label
                success_count += 1
            else:
                sample["h_label"] = ""
                error_count += 1
        except Exception as e:
            print(f"Error processing sample {idx}: {e}")
            sample["h_label"] = ""
            error_count += 1
        
        updated_data.append(sample)
        
        if args.sleep > 0 and idx < len(data) - 1:
            time.sleep(args.sleep)
    
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)
    
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(updated_data, f, indent=2, ensure_ascii=False)
    
    print(f"Complete: {len(updated_data)} samples, {success_count} successful, {error_count} errors")


if __name__ == "__main__":
    main()

