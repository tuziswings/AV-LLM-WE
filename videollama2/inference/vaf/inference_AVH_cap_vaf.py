import os
import json
import math
import argparse
import warnings
import traceback
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
import re
import sys
sys.path.append('./')
from videollama2 import model_init, mm_infer
from videollama2.utils import disable_torch_init
from videollama2.inference.vaf.apply_vaf_adapter import apply_vaf_to_model
import torch

from threadpoolctl import threadpool_limits

warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')


def split_list(lst, n):
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i:i+chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n, k):
    chunks = split_list(lst, n)
    return chunks[k]


class AVH_cap(Dataset):

    def __init__(self, questions, processor, processor2):
        self.questions = questions
        self.processor = processor
        self.processor2 = processor2

    def __len__(self):
        return len(self.questions)
    
    def __getitem__(self, idx):
        sample = self.questions[idx]

        text = sample['text']

        video_path = "/home/data/vgilab/sueyeon/datasets/AVHBench/videos/" + sample["video_id"] + ".mp4"
        question = text

        answer = sample["label"]

        audio_video_dict = self.processor(video_path, va=True)

        return {
            'audio_video':  audio_video_dict,
            'video_name':  video_path.split("/")[-1],
            'question':    question,
            'question_id': video_path.split("/")[-1],
            'answer':      answer,
        }


def collate_fn(batch):
    aud_vid  = [x['audio_video'] for x in batch]
    v_id = [x['video_name'] for x in batch]
    qus  = [x['question'] for x in batch]
    qid  = [x['question_id'] for x in batch]
    ans  = [x['answer'] for x in batch]
    return aud_vid, v_id, qus, qid, ans


def run_inference(args):
    disable_torch_init()

    if args.device.startswith('cuda:'):
        device_id = int(args.device.split(':')[1])
        torch.cuda.set_device(device_id)

    model_kwargs = {}
    model_kwargs['device_map'] = {"": args.device}
    
    model, processor, tokenizer = model_init(args.model_path, device=args.device, **model_kwargs)
    
    if not hasattr(model, 'hf_device_map') or model.hf_device_map is None:
        model = model.to(args.device)
    model.eval()

    if args.use_vaf:
        model = apply_vaf_to_model(
            model,
            enh_para=args.enh_para,
            sup_para=args.sup_para,
            visual_enhance=args.visual_enhance,
            audio_enhance=args.audio_enhance,
            layer_start=args.layer_start,
            layer_end=args.layer_end,
            track_changes=args.track_changes
        )

    gt_questions = json.load(open(args.question_file, "r"))
    gt_questions = get_chunk(gt_questions, args.num_chunks, args.chunk_idx)

    assert args.batch_size == 1, "Batch size must be 1 for inference"
    dataset = AVH_cap(gt_questions, processor['video'], processor["audio"])
    dataloader = DataLoader(
        dataset, 
        shuffle=False, 
        batch_size=args.batch_size, 
        num_workers=args.num_workers, 
        collate_fn=collate_fn
    )

    answer_file = args.output_file
    output_dir = os.path.dirname(answer_file)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    ans_file = open(answer_file, "w")

    for i, (aud_vid_tensors, video_names, questions, question_ids, answers) in enumerate(tqdm(dataloader)):
        audio_video_tensor = aud_vid_tensors[0]
        question     = questions[0]
        question_id  = video_names[0]
        answer       = answers[0]

        try:
            output = mm_infer(
                audio_video_tensor,
                question,
                model=model,
                tokenizer=tokenizer,
                modal='video',
                do_sample=False,
                generate_long=True,
                use_AVCD=args.use_AVCD
            )

            sample_set = {
                'id': question_id, 
                'question': question, 
                'answer': answer, 
                'pred': output
            }
            ans_file.write(json.dumps(sample_set) + "\n")
            ans_file.flush()
        except Exception as e:
            print(f"Error processing sample {question_id}: {str(e)}")
            traceback.print_exc()
            continue

    ans_file.close()
    
    if args.use_vaf and args.track_changes:
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            layers = model.model.layers
        elif hasattr(model, 'layers'):
            layers = model.layers
        else:
            layers = []
        
        all_layer_changes = []
        all_summaries = []
        for layer in layers:
            if hasattr(layer, 'self_attn') and hasattr(layer.self_attn, '_modality_changes'):
                layer_changes = layer.self_attn._modality_changes
                if layer_changes:
                    all_layer_changes.extend(layer_changes)
                
                summary = layer.self_attn.get_modality_changes_summary()
                if summary:
                    all_summaries.append(summary)
        
        if all_summaries:
            aggregated = {}
            for summary in all_summaries:
                for mod_name, mod_data in summary.items():
                    if mod_name not in aggregated:
                        aggregated[mod_name] = {
                            'avg_before': [],
                            'avg_after': [],
                            'avg_change': [],
                            'avg_change_pct': [],
                            'max_change': [],
                            'min_change': []
                        }
                    aggregated[mod_name]['avg_before'].append(mod_data['avg_before'])
                    aggregated[mod_name]['avg_after'].append(mod_data['avg_after'])
                    aggregated[mod_name]['avg_change'].append(mod_data['avg_change'])
                    aggregated[mod_name]['avg_change_pct'].append(mod_data['avg_change_pct'])
                    if 'max_change' in mod_data:
                        aggregated[mod_name]['max_change'].append(mod_data['max_change'])
                    if 'min_change' in mod_data:
                        aggregated[mod_name]['min_change'].append(mod_data['min_change'])
            
            final_summary = {}
            for mod_name, data in aggregated.items():
                final_summary[mod_name] = {
                    'avg_before': sum(data['avg_before']) / len(data['avg_before']),
                    'avg_after': sum(data['avg_after']) / len(data['avg_after']),
                    'avg_change': sum(data['avg_change']) / len(data['avg_change']),
                    'avg_change_pct': sum(data['avg_change_pct']) / len(data['avg_change_pct']),
                    'max_change': max(data['max_change']) if data['max_change'] else None,
                    'min_change': min(data['min_change']) if data['min_change'] else None
                }
            
            sorted_summary = sorted(final_summary.items(), 
                                   key=lambda x: abs(x[1]['avg_change']), 
                                   reverse=True)
            
            total_before = sum(mod_data['avg_before'] for _, mod_data in sorted_summary)
            total_after = sum(mod_data['avg_after'] for _, mod_data in sorted_summary)
            
            for mod_name, mod_data in sorted_summary:
                before_val = mod_data['avg_before']
                after_val = mod_data['avg_after']
                change_val = mod_data['avg_change']
                
                before_pct = (before_val / (total_before + 1e-8)) * 100
                after_pct = (after_val / (total_after + 1e-8)) * 100
                
                if abs(before_val) < 0.001 or abs(after_val) < 0.001:
                    before_str = f"{before_val:>12.6e}"
                    after_str = f"{after_val:>12.6e}"
                else:
                    before_str = f"{before_val:>12.6f}"
                    after_str = f"{after_val:>12.6f}"
                
                if abs(change_val) < 0.001:
                    change_str = f"{change_val:>+12.6e}"
                else:
                    change_str = f"{change_val:>+12.6f}"
                
                print(f"{mod_name:<12} {before_str} {before_pct:>9.2f}% {after_str} {after_pct:>9.2f}% {change_str} {mod_data['avg_change_pct']:>+9.2f}%")
            
            output_dir = os.path.dirname(answer_file) if os.path.dirname(answer_file) else "."
            base_name = os.path.basename(answer_file)
            name_without_ext, ext = os.path.splitext(base_name)
            changes_file = os.path.join(output_dir, f"{name_without_ext}_vaf_modality_changes{ext}")
            
            def convert_to_serializable(obj):
                if isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (torch.Tensor,)):
                    return obj.item() if obj.numel() == 1 else obj.tolist()
                elif isinstance(obj, (float, int)):
                    return float(obj) if isinstance(obj, (float,)) else int(obj)
                else:
                    return obj
            
            save_data = {
                'config': {
                    'enh_para': float(args.enh_para),
                    'sup_para': float(args.sup_para),
                    'visual_enhance': bool(args.visual_enhance),
                    'audio_enhance': bool(args.audio_enhance),
                    'layer_start': int(args.layer_start) if args.layer_start is not None else None,
                    'layer_end': int(args.layer_end) if args.layer_end is not None else None
                },
                'layer_changes': convert_to_serializable(all_layer_changes),
                'summary': {
                    'per_layer': convert_to_serializable(all_summaries),
                    'aggregated': convert_to_serializable(final_summary),
                    'sorted_by_change': [
                        {
                            'modality': mod_name,
                            'avg_before': float(mod_data['avg_before']),
                            'avg_after': float(mod_data['avg_after']),
                            'avg_change': float(mod_data['avg_change']),
                            'avg_change_pct': float(mod_data['avg_change_pct'])
                        }
                        for mod_name, mod_data in sorted_summary
                    ],
                    'most_changed': {
                        'modality': sorted_summary[0][0] if sorted_summary else None,
                        'avg_change': float(sorted_summary[0][1]['avg_change']) if sorted_summary else None,
                        'avg_change_pct': float(sorted_summary[0][1]['avg_change_pct']) if sorted_summary else None
                    } if sorted_summary else None
                }
            }
            
            with open(changes_file, 'w') as f:
                json.dump(save_data, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('--model-path', default="/home/data/vgilab/sueyeon/VideoLLaMA2.1-7B-AV")
    parser.add_argument('--video-folder', default="/home/data/vgilab/sueyeon/datasets/AVHBench/videos")
    parser.add_argument('--question-file', default="./json/AV_Captioning.json")
    parser.add_argument('--answer-file', required=False)
    parser.add_argument('--output-file', default="./results/AVH_cap_vaf.json")
    
    parser.add_argument('--use-vaf', action='store_true')
    parser.add_argument('--enh-para', type=float, default=1.15, help="Enhancement parameter for modality")
    parser.add_argument('--sup-para', type=float, default=0.95, help="Suppression parameter for system prompts")
    parser.add_argument('--visual-enhance', action='store_true', default=True)
    parser.add_argument('--no-visual-enhance', dest='visual_enhance', action='store_false')
    parser.add_argument('--audio-enhance', action='store_true', default=True)
    parser.add_argument('--no-audio-enhance', dest='audio_enhance', action='store_false')
    parser.add_argument('--layer-start', type=int, default=None)
    parser.add_argument('--layer-end', type=int, default=None)
    parser.add_argument('--track-changes', action='store_true')
    
    parser.add_argument("--use-AVCD", type=str, default=False)
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--device", type=str, required=False, default='cuda:0')
    parser.add_argument("--batch-size", type=int, required=False, default=1)
    parser.add_argument("--num-workers", type=int, required=False, default=0)
    parser.add_argument("--dataset", type=str, default="AVH_cap")
    
    args = parser.parse_args()

    with threadpool_limits(limits=4):
        run_inference(args)

