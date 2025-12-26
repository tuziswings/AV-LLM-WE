import os
import json
import argparse
import warnings
import traceback
import pickle
import random
from tqdm import tqdm

from torch.utils.data import Dataset, DataLoader
import sys
sys.path.append('./')
from videollama2 import model_init
from videollama2.utils import disable_torch_init
from videollama2.mm_utils import tokenizer_multimodal_token, KeywordsStoppingCriteria
from videollama2.constants import DEFAULT_VIDEO_TOKEN
import torch


from threadpoolctl import threadpool_limits

warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')


def create_hook(feat_list, loc='output'):
    if loc == 'output':
        def hook(module, input, output):
            if isinstance(output, tuple):
                feat_list.append(output[0])
            else:
                feat_list.append(output)
    else:
        def hook(module, input, output):
            if isinstance(input, tuple) and len(input) > 0:
                feat_list.append(input[0])
            else:
                feat_list.append(input)
    return hook


def sanitize_answer_span(total_length, start_idx, end_idx):
    if total_length == 0:
        return 0, 0

    start_idx = max(0, min(start_idx, total_length - 1))
    end_idx = max(start_idx + 1, min(end_idx, total_length))
    return start_idx, end_idx


def slice_sequence_tensor(tensor, seq_dim, start_idx, end_idx):
    if tensor is None:
        return None
    total_length = tensor.shape[seq_dim]
    if total_length == 0:
        return tensor
    start_idx, end_idx = sanitize_answer_span(total_length, start_idx, end_idx)
    slicer = [slice(None)] * tensor.ndim
    slicer[seq_dim] = slice(start_idx, end_idx)
    return tensor[tuple(slicer)]


class AVH_cap(Dataset):
    def __init__(self, data, processor, processor2, video_root):
        self.data = data
        self.processor = processor
        self.processor2 = processor2
        self.video_root = video_root

    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        sample = self.data[idx]

        video_id = sample['video_id']
        video_path = os.path.join(self.video_root, f"{video_id}.mp4")
        question = sample['question']
        answer = sample['answer']
        label = sample['label']

        audio_video_dict = self.processor(video_path, va=True)

        return {
            'audio_video': audio_video_dict,
            'video_name': video_path.split("/")[-1],
            'question': question,
            'question_id': video_id,
            'answer': answer,
            'label': label,
        }


def collate_fn(batch):
    aud_vid = [x['audio_video'] for x in batch]
    v_id = [x['video_name'] for x in batch]
    qus = [x['question'] for x in batch]
    qid = [x['question_id'] for x in batch]
    ans = [x['answer'] for x in batch]
    labels = [x['label'] for x in batch]
    return aud_vid, v_id, qus, qid, ans, labels


def register_hooks(model, ebd='mean+last'):
    model.attn_heads = []
    model.attn_residual = []
    model.mlp_residual = []
    
    hooks = []
    
    if ebd == 'mlp_residual':
        mlp_residual_hook = create_hook(model.mlp_residual)
    elif ebd in ['mean', 'last', 'mean+last']:
        return hooks
    else:
        attn_head_hook = create_hook(model.attn_heads, loc='input')
        attn_residual_hook = create_hook(model.attn_residual)
        mlp_residual_hook = create_hook(model.mlp_residual)
    
    if hasattr(model, 'model'):
        base_model = model.model
    else:
        base_model = model
    
    if hasattr(base_model, 'layers'):
        layers = base_model.layers
        for layer in layers:
            if ebd == 'mlp_residual':
                if hasattr(layer, 'mlp'):
                    hooks.append(layer.mlp.register_forward_hook(mlp_residual_hook))
            else:
                if hasattr(layer, 'self_attn'):
                    attn_module = layer.self_attn
                elif hasattr(layer, 'attn'):
                    attn_module = layer.attn
                else:
                    continue
                
                if hasattr(attn_module, 'o_proj'):
                    hooks.append(attn_module.o_proj.register_forward_hook(attn_head_hook))
                
                hooks.append(attn_module.register_forward_hook(attn_residual_hook))
                
                if hasattr(layer, 'mlp'):
                    hooks.append(layer.mlp.register_forward_hook(mlp_residual_hook))
    else:
        raise ValueError(f"Unknown model structure: {type(base_model)}")
    
    return hooks


def remove_hooks(hooks):
    for hook in hooks:
        hook.remove()


def extract_activations(audio_video_tensor, question, answer, model, tokenizer, device='cuda', ebd='mean+last', max_answer_length=512):
    modal_token = DEFAULT_VIDEO_TOKEN
    
    if hasattr(model, 'parameters'):
        first_param = next(model.parameters())
        actual_device = str(first_param.device)
    else:
        actual_device = device
    
    if isinstance(audio_video_tensor, dict):
        tensor = {k: v.half().to(actual_device) for k, v in audio_video_tensor.items()}
    else:
        tensor = audio_video_tensor.half().to(actual_device)
    tensor = [(tensor, 'video')]
    
    if model.config.model_type in ['videollama2', 'videollama2_mistral', 'videollama2_mixtral']:
        system_message = [
            {'role': 'system', 'content': (
                """<<SYS>>\nYou are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature."""
                """\n"""
                """If a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information.\n<</SYS>>""")
            }
        ]
    else:
        system_message = []
    
    messages_without_answer = system_message + [
        {'role': 'user', 'content': modal_token + '\n' + question}
    ]
    message = messages_without_answer + [
        {'role': 'assistant', 'content': answer}
    ]
    
    prompt = tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=False)
    prefix_ids = tokenizer.apply_chat_template(
        messages_without_answer,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors='pt'
    )
    answer_start_idx = int(prefix_ids.shape[-1])
    
    input_ids = tokenizer_multimodal_token(prompt, tokenizer, modal_token, return_tensors='pt').unsqueeze(0).long().to(actual_device)
    attention_mask = input_ids.ne(tokenizer.pad_token_id).long().to(actual_device)
    answer_end_idx = int(input_ids.shape[-1])
    answer_span = (answer_start_idx, answer_end_idx)
    
    need_hidden_states = ebd in ['mean', 'last', 'mean+last', 'all']
    
    with torch.no_grad():
        result = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=tensor,
            output_hidden_states=need_hidden_states,
            return_dict=True
        )
        if isinstance(result, tuple):
            outputs = result[0]
        else:
            outputs = result
    
    if len(model.attn_heads) > 0:
        num_heads = model.config.num_attention_heads
        head_dim = model.config.hidden_size // num_heads
        
        attn_heads_list = []
        for attn_head in model.attn_heads:
            batch, seq_len, hidden = attn_head.shape
            attn_heads_list.append(attn_head.view(batch, seq_len, num_heads, head_dim).cpu())
        attn_heads = torch.stack(attn_heads_list)
        attn_heads = slice_sequence_tensor(attn_heads, 2, *answer_span)
        del attn_heads_list
    else:
        attn_heads = None
    
    if len(model.attn_residual) > 0:
        attn_residual_list = []
        for x in model.attn_residual:
            attn_residual_list.append(x.cpu())
            del x
        attn_residual = torch.stack(attn_residual_list)
        attn_residual = slice_sequence_tensor(attn_residual, 2, *answer_span)
        del attn_residual_list
        model.attn_residual.clear()
    else:
        attn_residual = None
    
    if len(model.mlp_residual) > 0:
        mlp_residual_list = []
        for x in model.mlp_residual:
            mlp_residual_list.append(x.cpu())
            del x
        mlp_residual = torch.stack(mlp_residual_list)
        mlp_residual = slice_sequence_tensor(mlp_residual, 2, *answer_span)
        del mlp_residual_list
        model.mlp_residual.clear()
    else:
        mlp_residual = None
    
    if hasattr(outputs, 'hidden_states') and outputs.hidden_states is not None:
        hidden_states_list = [x.cpu() for x in outputs.hidden_states[1:]]
        hidden_states = torch.stack(hidden_states_list)
        hidden_states = slice_sequence_tensor(hidden_states, 2, *answer_span)
        del hidden_states_list
    else:
        hidden_states = None
    
    del input_ids, attention_mask, tensor, outputs, result
    if isinstance(audio_video_tensor, dict):
        for k, v in audio_video_tensor.items():
            del v
    torch.cuda.empty_cache()
    
    return hidden_states, mlp_residual, attn_residual, attn_heads


def build_dataset(json_file, video_root, sampling="first", num_samples=None, num_chunks=1, chunk_idx=0):
    with open(json_file, 'r') as f:
        annotations = json.load(f)
    
    if num_chunks > 1:
        total_samples = len(annotations)
        chunk_size = total_samples // num_chunks
        start_idx = chunk_idx * chunk_size
        if chunk_idx == num_chunks - 1:
            end_idx = total_samples
        else:
            end_idx = start_idx + chunk_size
        annotations = annotations[start_idx:end_idx]
    
    if num_samples:
        if num_samples > len(annotations):
            pass
        elif sampling == "first":
            annotations = annotations[:num_samples]
        elif sampling == "random":
            annotations = random.sample(annotations, num_samples)
        else:
            raise ValueError(f"Unsupported sampling strategy: {sampling}")
    
    def build_entry(ann, answer, label):
        return {
            "video_id": ann['video_id'],
            "question": ann.get('text', 'Describe what you see and hear in a single sentence.'),
            "answer": answer,
            "label": label
        }
    
    pos_data = [build_entry(ann, ann['h_label'], 0) for ann in annotations if 'h_label' in ann]
    
    neg_data = [build_entry(ann, ann['label'], 1) for ann in annotations if 'label' in ann]
    
    return pos_data, neg_data


def run_extract_activations(args):
    disable_torch_init()

    if args.device.startswith('cuda:'):
        device_id = int(args.device.split(':')[1])
        torch.cuda.set_device(device_id)

    model, processor, tokenizer = model_init(args.model_path, device=args.device)
    model = model.to(args.device)
    model.eval()

    if hasattr(model.config, 'use_cache'):
        model.config.use_cache = False
    
    first_param = next(model.parameters())
    actual_device = str(first_param.device)
    
    args.actual_device = actual_device

    pos_data, neg_data = build_dataset(
        args.question_file,
        args.video_folder,
        sampling=args.sampling,
        num_samples=args.num_samples,
        num_chunks=args.num_chunks,
        chunk_idx=args.chunk_idx
    )
    data = pos_data + neg_data
    

    assert args.batch_size == 1, "Batch size must be 1 for activation extraction"
    dataset = AVH_cap(data, processor['video'], processor["audio"], args.video_folder)
    dataloader = DataLoader(
        dataset, 
        shuffle=False, 
        batch_size=args.batch_size, 
        num_workers=args.num_workers, 
        collate_fn=collate_fn,
        pin_memory=False,
        persistent_workers=False
    )

    hooks = register_hooks(model, ebd=args.ebd)
    
    all_results = []
    oom_count = 0
    max_oom_before_exit = args.max_oom_before_exit

    for i, (aud_vid_tensors, video_names, questions, question_ids, answers, labels) in enumerate(tqdm(dataloader)):
        audio_video_tensor = aud_vid_tensors[0]
        question = questions[0]
        question_id = question_ids[0]
        answer = answers[0]
        label = labels[0]
        
        try:
            model.attn_heads = []
            model.attn_residual = []
            model.mlp_residual = []
            
            actual_device = getattr(args, 'actual_device', args.device)
            hidden_states, mlp_residual, attn_residual, attn_heads = extract_activations(
                audio_video_tensor,
                question,
                answer,
                model,
                tokenizer,
                device=actual_device,
                ebd=args.ebd
            )
            
            out = {
                "video_id": question_id,
                "question": question,
                "answer": answer,
                "label": label,
            }
            
            if args.ebd == 'mean':
                if hidden_states is not None:
                    out["hidden_states_mean"] = hidden_states.mean(2)
                    del hidden_states
                if mlp_residual is not None:
                    del mlp_residual
                if attn_residual is not None:
                    del attn_residual
                if attn_heads is not None:
                    del attn_heads
            elif args.ebd == 'last':
                if hidden_states is not None:
                    out["hidden_states"] = hidden_states[:, :, -1]
                    del hidden_states
                if mlp_residual is not None:
                    del mlp_residual
                if attn_residual is not None:
                    del attn_residual
                if attn_heads is not None:
                    del attn_heads
            elif args.ebd == 'mean+last':
                if hidden_states is not None:
                    out["hidden_states"] = hidden_states[:, :, -1]
                    out["hidden_states_mean"] = hidden_states.mean(2)
                    del hidden_states
                if mlp_residual is not None:
                    del mlp_residual
                if attn_residual is not None:
                    del attn_residual
                if attn_heads is not None:
                    del attn_heads
            elif args.ebd == 'mlp_residual':
                if mlp_residual is not None:
                    out["mlp_residual"] = mlp_residual[:, :, -1]
                    del mlp_residual
                if hidden_states is not None:
                    del hidden_states
                if attn_residual is not None:
                    del attn_residual
                if attn_heads is not None:
                    del attn_heads
            else:
                if attn_residual is not None:
                    out["attn_residual"] = attn_residual[:, :, -1]
                    del attn_residual
                if hidden_states is not None:
                    out["hidden_states"] = hidden_states[:, :, -1]
                    out["hidden_states_mean"] = hidden_states.mean(2)
                    del hidden_states
                if mlp_residual is not None:
                    out["mlp_residual"] = mlp_residual[:, :, -1]
                    del mlp_residual
                if attn_heads is not None:
                    out["attn_heads"] = attn_heads[:, :, -1]
                    del attn_heads
            
            all_results.append(out)
            
            oom_count = 0
            
            if args.ebd == 'mlp_residual':
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            elif (i + 1) % 5 == 0:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            if (i + 1) % 100 == 0:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            
            if args.checkpoint_interval > 0 and (i + 1) % args.checkpoint_interval == 0:
                checkpoint_file = args.output_file.replace('.pkl', f'_checkpoint_{i+1}.pkl')
                with open(checkpoint_file, 'wb') as f:
                    pickle.dump(all_results, f)
            
        except torch.cuda.OutOfMemoryError as e:
            oom_count += 1
            print(f"\n[OOM Error #{oom_count}] Processing {question_id}: {e}")
            
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            
            if max_oom_before_exit > 0 and oom_count >= max_oom_before_exit:
                print(f"\n[FATAL] {max_oom_before_exit} consecutive OOM errors. Stopping execution.")
                
                if len(all_results) > 0:
                    error_output_file = args.output_file.replace('.pkl', f'_partial_{len(all_results)}.pkl')
                    with open(error_output_file, 'wb') as f:
                        pickle.dump(all_results, f)
                    print(f"Partial results saved to: {error_output_file}")
                
                remove_hooks(hooks)
                raise RuntimeError(f"Stopped due to {max_oom_before_exit} consecutive OOM errors")
            
            continue
            
        except Exception as e:
            traceback.print_exc()
            torch.cuda.empty_cache()
            continue
        
        del audio_video_tensor, question, answer
        if args.ebd == 'mlp_residual':
            if hasattr(model, 'mlp_residual'):
                model.mlp_residual.clear()
            if hasattr(model, 'attn_residual'):
                model.attn_residual.clear()
            if hasattr(model, 'attn_heads'):
                model.attn_heads.clear()
        torch.cuda.empty_cache()
    
    remove_hooks(hooks)
    
    output_dir = os.path.dirname(args.output_file) or "."
    os.makedirs(output_dir, exist_ok=True)
    with open(args.output_file, 'wb') as f:
        pickle.dump(all_results, f)
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--model-path', default="/home/data/vgilab/sueyeon/VideoLLaMA2.1-7B-AV")
    parser.add_argument('--video-folder', default="/home/data/vgilab/sueyeon/datasets/AVHBench/videos")
    parser.add_argument('--question-file', default="./json/AV_Captioning_with_h_label.json")
    parser.add_argument('--output-file', default="/home/data/vgilab/sueyeon/AVCD/results/activations/mean/20251124_lurestyle/activations.pkl")
    parser.add_argument("--num-chunks", type=int, default=1)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--device", type=str, required=False, default='cuda:0')
    parser.add_argument("--batch-size", type=int, required=False, default=1)
    parser.add_argument("--num-workers", type=int, required=False, default=0)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--sampling", choices=['first', 'random'], default='first')
    parser.add_argument("--checkpoint-interval", type=int, default=500)
    parser.add_argument("--max-oom-before-exit", type=int, default=3)
    parser.add_argument("--ebd", type=str, choices=['mean', 'last', 'mean+last', 'mlp_residual', 'all'], default='mean')
    args = parser.parse_args()

    with threadpool_limits(limits=4):
        run_extract_activations(args)

