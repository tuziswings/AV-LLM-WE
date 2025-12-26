import torch
from typing import Optional, Tuple
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from videollama2.inference.vaf.attn_adapter_vaf import VAFAttnAdapter


def apply_vaf_to_model(model, 
                       enh_para: float = 1.15,
                       sup_para: float = 0.95,
                       visual_enhance: bool = True,
                       audio_enhance: bool = True,
                       layer_start: Optional[int] = None,
                       layer_end: Optional[int] = None,
                       track_changes: bool = False):
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        layers = model.model.layers
    elif hasattr(model, 'layers'):
        layers = model.layers
    else:
        raise ValueError("Cannot find model layers")
    
    num_layers = len(layers)
    
    if layer_start is None:
        layer_start = max(0, num_layers // 3)
    if layer_end is None:
        layer_end = min(num_layers, 2 * num_layers // 3)
    
    applied_count = 0
    for i in range(layer_start, layer_end):
        if hasattr(layers[i], 'self_attn'):
            original_attn = layers[i].self_attn
            
            if not hasattr(original_attn, 'config'):
                continue
            
            try:
                device = next(original_attn.parameters()).device
                dtype = next(original_attn.parameters()).dtype
            except Exception:
                continue
            
            try:
                adapter = VAFAttnAdapter(
                    config=original_attn.config,
                    layer_idx=original_attn.layer_idx if hasattr(original_attn, 'layer_idx') else i,
                    enh_para=enh_para,
                    sup_para=sup_para,
                    visual_enhance=visual_enhance,
                    audio_enhance=audio_enhance
                )
                if track_changes:
                    adapter._track_changes = True
            except Exception:
                continue
            
            try:
                adapter = adapter.to(device=device, dtype=dtype)
            except Exception:
                continue
            
            try:
                original_state_dict = original_attn.state_dict()
                original_state_dict = {k: v.to(device=device) if v.device != device else v 
                                     for k, v in original_state_dict.items()}
                
                adapter.load_state_dict(original_state_dict, strict=False)
            except Exception:
                try:
                    adapter_dict = adapter.state_dict()
                    original_dict = original_attn.state_dict()
                    compatible_dict = {k: v.to(device=device) if v.device != device else v 
                                     for k, v in original_dict.items() 
                                     if k in adapter_dict and adapter_dict[k].shape == v.shape}
                    adapter.load_state_dict(compatible_dict, strict=False)
                except Exception:
                    continue
            
            try:
                adapter = adapter.to(device=device)
            except Exception:
                continue
            
            layers[i].self_attn = adapter
            applied_count += 1
    
    if applied_count == 0:
        raise ValueError("No layers were successfully modified")
    
    try:
        first_param = next(model.parameters())
        target_device = first_param.device
        
        devices = set()
        for param in model.parameters():
            devices.add(str(param.device))
        
        if len(devices) > 1:
            model = model.to(target_device)
    except Exception:
        pass
    
    return model
