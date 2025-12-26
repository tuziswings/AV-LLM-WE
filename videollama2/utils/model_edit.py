import os
import sys
sys.path.append('./')
import shutil
import argparse
import numpy as np
import random
import pickle
import torch
import torch.backends.cudnn as cudnn
from collections import OrderedDict

from videollama2 import model_init
from videollama2.utils import disable_torch_init

import importlib.util
halluedit_path = os.path.join(os.path.dirname(__file__), 'halluedit.py')
spec = importlib.util.spec_from_file_location("halluedit", halluedit_path)
halluedit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(halluedit_module)
HalluEdit = halluedit_module.HalluEdit


def setup_seeds(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def _resolve_sample_id(entry):
    for key in ('video_id', 'id', 'question_id', 'image', 'image_path'):
        if key in entry:
            return entry[key]
    return None


def load_embedding_data(pkl_path, loc):
    if not os.path.exists(pkl_path):
        raise FileNotFoundError(f"File not found: {pkl_path}")
    
    with open(pkl_path, 'rb') as file:
        data = pickle.load(file)
    
    samples = OrderedDict()
    duplicate_counts = {"pos": 0, "neg": 0}
    
    for entry in data:
        sample_id = _resolve_sample_id(entry)
        if sample_id is None:
            continue
        
        embedding = entry.get(loc)
        if embedding is None:
            continue
        
        label = entry.get('label')
        if label not in (0, 1):
            continue
        
        sample = samples.setdefault(sample_id, {'pos': None, 'neg': None})
        tensor_embed = torch.as_tensor(embedding).float()
        
        if label == 0:
            if sample['pos'] is not None:
                duplicate_counts['pos'] += 1
                continue
            sample['pos'] = tensor_embed
        else:
            if sample['neg'] is not None:
                duplicate_counts['neg'] += 1
                continue
            sample['neg'] = tensor_embed
    
    paired_ids = [sid for sid, vals in samples.items() if vals['pos'] is not None and vals['neg'] is not None]
    if not paired_ids:
        raise ValueError("No paired positive/negative samples found")
    
    dropped = len(samples) - len(paired_ids)
    if dropped > 0:
        print(f"Skipped {dropped} samples without both labels")
    if duplicate_counts['pos'] or duplicate_counts['neg']:
        print(f"Detected duplicates - pos: {duplicate_counts['pos']}, neg: {duplicate_counts['neg']}. Kept first occurrence only.")
    
    pos_data = torch.stack([samples[sid]['pos'] for sid in paired_ids])
    neg_data = torch.stack([samples[sid]['neg'] for sid in paired_ids])
    
    print(f'Aligned {len(paired_ids)} paired samples')
    
    return pos_data, neg_data


def save_model_and_config(tokenizer, edited_model, save_path, model_path):
    os.makedirs(save_path, exist_ok=True)
    
    tokenizer.save_pretrained(save_path)
    
    config_files = ['config.json', 'preprocessor_config.json', 'configuration.json']
    for config_name in config_files:
        config_path = os.path.join(model_path, config_name)
        if os.path.exists(config_path):
            shutil.copy(config_path, os.path.join(save_path, config_name))
        else:
            if config_name == 'config.json':
                print(f"{config_name} not found in {model_path}")
    
    mm_projector_path = os.path.join(model_path, 'mm_projector.bin')
    if os.path.exists(mm_projector_path):
        shutil.copy(mm_projector_path, os.path.join(save_path, 'mm_projector.bin'))
    
    edited_model.save_pretrained(save_path, safe_serialization=True)
    
    generation_config_path = os.path.join(model_path, 'generation_config.json')
    if os.path.exists(generation_config_path):
        shutil.copy(generation_config_path, os.path.join(save_path, 'generation_config.json'))
    
    print(f'Successfully saved {save_path}')


def main(args):
    setup_seeds(args.seed)
    
    disable_torch_init()
    model_kwargs = {}
    model_kwargs['device_map'] = {"": args.device}
    
    model, processor, tokenizer = model_init(
        args.model_path, 
        device=args.device,
        **model_kwargs
    )
    
    model = model.to(args.device)
    model.eval()
    
    if args.emb_path is not None:
        loc = {
            'mean': 'hidden_states_mean',
            'last': 'hidden_states',
            'mlp_residual': 'mlp_residual'
        }.get(args.ebd)
        
        pos_data, neg_data = load_embedding_data(args.emb_path, loc=loc)
        
        if pos_data.shape == neg_data.shape:
            diff = (neg_data - pos_data).abs().mean().item()
            if diff < 1e-6:
                print(f"pos_data and neg_data almost same)")
    else:
        raise ValueError("--emb-path is required")
    
    if args.lowest_layer == -1 or args.highest_layer == -1:
        layer_range = None
    else:
        layer_range = np.arange(args.lowest_layer, args.highest_layer)
    
    editor = HalluEdit(
        model=model,
        tokenizer=tokenizer,
        ebd=args.ebd,
        centering=args.centering,
        alpha=args.alpha,
        top_k_ranks=args.top_k_ranks,
        edit_layer_range=layer_range,
        random_dps=True
    )
    
    edited_model = editor.apply_edit_end_to_end(
        pos_data, 
        neg_data,
        edit_keys=args.edit_keys,
        edit_values=args.edit_values,
        layer_range=layer_range,
        edit_strength=args.edit_strength
    )
    
    save_dir = args.save_model_dir
    os.makedirs(save_dir, exist_ok=True)
    
    save_tag = f"-{args.save}" if args.save is not None else ""
    strength_tag = f"-str{args.edit_strength:.1f}" if args.edit_strength < 1.0 else ""
    save_name = f"VideoLLaMA2-top{args.top_k_ranks}-{args.lowest_layer}-{args.highest_layer}{strength_tag}{save_tag}"
    save_path = os.path.join(args.save_model_dir, save_name)
    
    save_model_and_config(tokenizer, edited_model, save_path, args.model_path)
    
    print(f'Model editing completed! Saved to: {save_path}')
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog='VideoLLaMA2 Model Editing')
    
    parser.add_argument("--model-path", type=str, 
                       default="/home/data/vgilab/sueyeon/VideoLLaMA2.1-7B-AV")
    parser.add_argument("--device", type=str, default='cuda:0')
    
    parser.add_argument("--emb-path", type=str,
                       default="./results/activations/mean/activations_AVH_cap_mean.pkl")
    
    parser.add_argument("--centering", action="store_true", default=False)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--ebd", choices=['mean', 'last', 'mlp_residual'], default='mean')
    parser.add_argument("--edit-keys", action="store_true", default=False)
    parser.add_argument("--edit-values", action="store_true", default=True)
    
    parser.add_argument("--top-k-ranks", type=int, default=4)
    parser.add_argument("--lowest-layer", type=int, default=16)
    parser.add_argument("--highest-layer", type=int, default=27)
    parser.add_argument("--edit-strength", type=float, default=1.0)
    
    parser.add_argument("--save-model-dir", type=str, default="./output/edited_model")
    parser.add_argument("--save", type=str, default="AVH_cap")
    parser.add_argument("--seed", type=int, default=42)
    
    args = parser.parse_args()
    main(args)

