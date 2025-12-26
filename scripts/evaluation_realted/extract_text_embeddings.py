import os
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from videollama2 import model_init
from videollama2.utils import disable_torch_init

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')


def extract_text_embedding(text, model, tokenizer, device='cuda', method='last_token'):
    model.eval()
    
    message = [{'role': 'user', 'content': text}]
    prompt_text = tokenizer.apply_chat_template(
        message, 
        tokenize=False, 
        add_generation_prompt=False
    )
    
    input_ids = tokenizer(
        prompt_text,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=512
    ).to(device)
    
    with torch.no_grad():
        result = model(
            input_ids=input_ids['input_ids'],
            attention_mask=input_ids['attention_mask'],
            images=None,
            output_hidden_states=True,
            return_dict=True
        )
        
        if isinstance(result, tuple):
            outputs = result[0]
        else:
            outputs = result
        
        hidden_states = outputs.hidden_states[-1]
        
        if method == 'last_token':
            seq_lengths = input_ids['attention_mask'].sum(dim=1) - 1
            embeddings = hidden_states[torch.arange(hidden_states.size(0)), seq_lengths]
        elif method == 'mean':
            attention_mask = input_ids['attention_mask'].unsqueeze(-1).float()
            masked_hidden = hidden_states * attention_mask
            embeddings = masked_hidden.sum(dim=1) / attention_mask.sum(dim=1)
        elif method == 'pooler':
            embeddings = hidden_states[:, 0, :]
        else:
            raise ValueError(f"Unknown method: {method}")
    
    return embeddings.cpu().numpy()


def load_json_data(json_path, field1='answer', field2='pred', id_field='id'):
    samples = []
    
    with open(json_path, 'r', encoding='utf-8') as f:
        first_line = f.readline().strip()
        f.seek(0)
        
        if first_line.startswith('{') and not first_line.startswith('[{'):
            for line in f:
                line = line.strip()
                if line:
                    try:
                        sample = json.loads(line)
                        samples.append(sample)
                    except json.JSONDecodeError:
                        continue
        else:
            try:
                data = json.load(f)
                if isinstance(data, list):
                    samples = data
                else:
                    samples = [data]
            except json.JSONDecodeError:
                f.seek(0)
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            sample = json.loads(line)
                            samples.append(sample)
                        except json.JSONDecodeError:
                            continue
    
    texts = []
    labels = []
    ids = []
    
    for sample in samples:
        sample_id = sample.get(id_field) or sample.get('video_id') or sample.get('id', 'unknown')
        
        if field1 in sample and sample[field1]:
            texts.append(sample[field1])
            labels.append(field1)
            ids.append(sample_id)
        
        if field2 in sample and sample[field2]:
            texts.append(sample[field2])
            labels.append(field2)
            ids.append(sample_id)
    
    return texts, labels, ids


def visualize_embeddings(embeddings, labels, ids, output_path, method='tsne', n_components=2, field1='label', field2='h_label'):
    if method == 'tsne':
        reducer = TSNE(n_components=n_components, random_state=42, perplexity=30)
        reduced = reducer.fit_transform(embeddings)
    elif method == 'pca':
        reducer = PCA(n_components=n_components, random_state=42)
        reduced = reducer.fit_transform(embeddings)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    unique_labels = list(set(labels))
    field1_label = field1 if field1 in unique_labels else (unique_labels[0] if len(unique_labels) > 0 else 'field1')
    field2_label = field2 if field2 in unique_labels else (unique_labels[1] if len(unique_labels) > 1 else 'field2')
    
    field1_mask = np.array(labels) == field1_label
    field2_mask = np.array(labels) == field2_label
    
    if n_components == 2:
        fig, ax = plt.subplots(figsize=(12, 10))
        
        if field1_mask.sum() > 0:
            ax.scatter(
                reduced[field1_mask, 0], 
                reduced[field1_mask, 1],
                c='blue', 
                label=f'{field1_label}',
                alpha=0.6,
                s=50
            )
        if field2_mask.sum() > 0:
            ax.scatter(
                reduced[field2_mask, 0], 
                reduced[field2_mask, 1],
                c='red', 
                label=f'{field2_label}',
                alpha=0.6,
                s=50
            )
        
        ax.set_xlabel(f'{method.upper()} Component 1', fontsize=12)
        ax.set_ylabel(f'{method.upper()} Component 2', fontsize=12)
        ax.set_title(f'Text Embeddings Visualization ({method.upper()})', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
    elif n_components == 3:
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        if field1_mask.sum() > 0:
            ax.scatter(
                reduced[field1_mask, 0], 
                reduced[field1_mask, 1],
                reduced[field1_mask, 2],
                c='blue', 
                label=f'{field1_label}',
                alpha=0.6,
                s=50
            )
        if field2_mask.sum() > 0:
            ax.scatter(
                reduced[field2_mask, 0], 
                reduced[field2_mask, 1],
                reduced[field2_mask, 2],
                c='red', 
                label=f'{field2_label}',
                alpha=0.6,
                s=50
            )
        
        ax.set_xlabel(f'{method.upper()} Component 1', fontsize=12)
        ax.set_ylabel(f'{method.upper()} Component 2', fontsize=12)
        ax.set_zlabel(f'{method.upper()} Component 3', fontsize=12)
        ax.set_title(f'Text Embeddings Visualization ({method.upper()})', fontsize=14)
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Visualization saved: {output_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--json_path', type=str, required=True)
    parser.add_argument('--model_path', type=str, default='DAMO-NLP-SG/VideoLLaMA2-7B')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--output_dir', type=str, default='./embeddings_output')
    parser.add_argument('--method', type=str, default='last_token', choices=['last_token', 'mean', 'pooler'])
    parser.add_argument('--viz_method', type=str, default='tsne', choices=['tsne', 'pca'])
    parser.add_argument('--n_components', type=int, default=2, choices=[2, 3])
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--field1', type=str, default='answer')
    parser.add_argument('--field2', type=str, default='pred')
    parser.add_argument('--id_field', type=str, default='id')
    
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    disable_torch_init()
    model, processor, tokenizer = model_init(args.model_path, device=args.device)
    model.eval()
    
    texts, labels, ids = load_json_data(args.json_path, field1=args.field1, field2=args.field2, id_field=args.id_field)
    
    if args.max_samples:
        texts = texts[:args.max_samples]
        labels = labels[:args.max_samples]
        ids = ids[:args.max_samples]
    
    embeddings = []
    
    for text in tqdm(texts, desc="Extracting embeddings"):
        try:
            emb = extract_text_embedding(
                text, 
                model, 
                tokenizer, 
                device=args.device,
                method=args.method
            )
            embeddings.append(emb[0])
        except Exception as e:
            print(f"Error processing text: {e}")
            embeddings.append(None)
    
    valid_indices = [i for i, emb in enumerate(embeddings) if emb is not None]
    embeddings = np.array([embeddings[i] for i in valid_indices])
    labels = [labels[i] for i in valid_indices]
    ids = [ids[i] for i in valid_indices]
    
    print(f"Valid embeddings: {len(embeddings)}")
    
    embeddings_path = os.path.join(args.output_dir, 'embeddings.npy')
    np.save(embeddings_path, embeddings)
    print(f"Embeddings saved: {embeddings_path}")
    
    metadata = {
        'labels': labels,
        'ids': ids,
        'method': args.method,
        'embedding_shape': embeddings.shape
    }
    metadata_path = os.path.join(args.output_dir, 'metadata.json')
    with open(metadata_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Metadata saved: {metadata_path}")
    
    viz_path = os.path.join(
        args.output_dir, 
        f'visualization_{args.viz_method}_{args.n_components}d.png'
    )
    visualize_embeddings(
        embeddings, 
        labels, 
        ids, 
        viz_path,
        method=args.viz_method,
        n_components=args.n_components,
        field1=args.field1,
        field2=args.field2
    )
    
    print(f"\nComplete! Results saved to {args.output_dir}.")


if __name__ == '__main__':
    main()

