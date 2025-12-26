import math
import torch
import torch.nn.functional as F
from torch import nn
from typing import Optional, Tuple
import sys
import os

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from videollama2.model.qwen import Qwen2SdpaAttention, repeat_kv, apply_rotary_pos_emb


class VAFAttnAdapter(Qwen2SdpaAttention):
    
    def __init__(self, config, layer_idx: Optional[int] = None, 
                 enh_para: float = 1.15, sup_para: float = 0.95,
                 visual_enhance: bool = True, audio_enhance: bool = True):
        super().__init__(config, layer_idx)
        self.enh_para = enh_para
        self.sup_para = sup_para
        self.visual_enhance = visual_enhance
        self.audio_enhance = audio_enhance
        
        self.SYS_LEN = 14
        self.VIDEO_LEN = 676
        self.AUDIO_LEN = 1496
        
        self._track_changes = False
        self._modality_changes = []
        
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        layer_idx = None,
        modality = None,
        threshold = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        if output_attentions:
            return super().forward(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                layer_idx=layer_idx,
                modality=modality,
                threshold=threshold,
            )

        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None and kv_seq_len == 1:
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        causal_mask = attention_mask
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        if query_states.device.type == "cuda" and attention_mask is not None:
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()

        is_causal = True if causal_mask is None and q_len > 1 else False

        query_states = query_states.to(torch.float32)
        key_states = key_states.to(torch.float32)
        value_states = value_states.to(torch.float32)

        L, S = query_states.size(-2), key_states.size(-2)
        scale_factor = 1 / math.sqrt(self.head_dim)

        attn_weights = query_states @ key_states.transpose(-2, -1) * scale_factor

        if attn_weights.size() != (bsz, self.num_heads, L, S):
            raise ValueError(
                f"Attention weights should be of size {(bsz, self.num_heads, L, S)}, but is"
                f" {attn_weights.size()}"
            )

        attn_weights_before = None
        if self._track_changes:
            attn_weights_before = attn_weights.clone()

        
        if q_len > self.SYS_LEN + self.VIDEO_LEN + self.AUDIO_LEN:
            text_start = self.SYS_LEN + self.VIDEO_LEN + self.AUDIO_LEN
            video_start = self.SYS_LEN
            video_end = self.SYS_LEN + self.VIDEO_LEN
            audio_start = self.SYS_LEN + self.VIDEO_LEN
            audio_end = self.SYS_LEN + self.VIDEO_LEN + self.AUDIO_LEN
            
            if text_start < L and video_end <= S and audio_end <= S:
                if self.visual_enhance:
                    attn_weights[:, :, text_start:, video_start:video_end] = \
                        self.enh_para * attn_weights[:, :, text_start:, video_start:video_end]
                
                if self.audio_enhance:
                    attn_weights[:, :, text_start:, audio_start:audio_end] = \
                        self.enh_para * attn_weights[:, :, text_start:, audio_start:audio_end]
                
                if self.SYS_LEN > 0 and self.SYS_LEN <= S:
                    attn_weights[:, :, text_start:, :self.SYS_LEN] = \
                        self.sup_para * attn_weights[:, :, text_start:, :self.SYS_LEN]
        else:
            video_start = self.SYS_LEN
            video_end = self.SYS_LEN + self.VIDEO_LEN
            audio_start = self.SYS_LEN + self.VIDEO_LEN
            audio_end = self.SYS_LEN + self.VIDEO_LEN + self.AUDIO_LEN
            
            if video_end <= S and audio_end <= S:
                if self.visual_enhance:
                    attn_weights[:, :, :, video_start:video_end] = \
                        self.enh_para * attn_weights[:, :, :, video_start:video_end]
                
                if self.audio_enhance:
                    attn_weights[:, :, :, audio_start:audio_end] = \
                        self.enh_para * attn_weights[:, :, :, audio_start:audio_end]
                
                if self.SYS_LEN > 0 and self.SYS_LEN <= S:
                    attn_weights[:, :, :, :self.SYS_LEN] = \
                        self.sup_para * attn_weights[:, :, :, :self.SYS_LEN]

        attn_weights_after_amp = None
        if self._track_changes:
            attn_weights_after_amp = attn_weights.clone()
        
        attn_bias = torch.zeros(L, S, dtype=query_states.dtype, device=query_states.device)
        temp_mask = torch.ones(L, S, dtype=torch.float32, device=query_states.device).tril(diagonal=0)
        attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
        attn_weights += attn_bias
        
        attn_weights = torch.softmax(attn_weights.to(torch.float32), dim=-1)
        attn_weights = torch.dropout(attn_weights, 0.0, train=True)

        if self._track_changes and attn_weights_before is not None and attn_weights_after_amp is not None:
            attn_bias_for_comparison = torch.zeros(L, S, dtype=query_states.dtype, device=query_states.device)
            temp_mask_for_comparison = torch.ones(L, S, dtype=torch.float32, device=query_states.device).tril(diagonal=0)
            attn_bias_for_comparison.masked_fill_(temp_mask_for_comparison.logical_not(), float("-inf"))
            self._analyze_modality_changes(attn_weights_before, attn_weights_after_amp, attn_weights, attn_bias_for_comparison, L, S)

        if L > 0:
            last_query = attn_weights[:, :, -1, :].unsqueeze(-1).to(torch.float)
        else:
            last_query = None

        attn_output = attn_weights @ value_states.to(torch.float32)
        attn_output = attn_output.to(torch.float16)

        del attn_weights

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if modality is None and attn_output.size(1) != 1 and last_query is not None:
            return attn_output, None, past_key_value, [last_query]

        return attn_output, None, past_key_value
    
    def _analyze_modality_changes(self, attn_before, attn_after_amp, attn_after_softmax, attn_bias, q_len, kv_len):
        sys_start, sys_end = 0, self.SYS_LEN
        video_start, video_end = self.SYS_LEN, self.SYS_LEN + self.VIDEO_LEN
        audio_start, audio_end = self.SYS_LEN + self.VIDEO_LEN, self.SYS_LEN + self.VIDEO_LEN + self.AUDIO_LEN
        text_start = self.SYS_LEN + self.VIDEO_LEN + self.AUDIO_LEN
        
        if q_len > text_start and kv_len >= audio_end:
            text_attn_before = attn_before[:, :, text_start:, :]
            text_attn_after_amp = attn_after_amp[:, :, text_start:, :]
            text_attn_after = attn_after_softmax[:, :, text_start:, :]
            
            text_attn_bias = attn_bias[text_start:, :]
            text_attn_before_masked = text_attn_before + text_attn_bias.unsqueeze(0).unsqueeze(0)
            text_attn_after_amp_masked = text_attn_after_amp + text_attn_bias.unsqueeze(0).unsqueeze(0)
            
            text_attn_before_softmax = torch.softmax(text_attn_before_masked, dim=-1)
            text_attn_after_amp_softmax = torch.softmax(text_attn_after_amp_masked, dim=-1)
            
            modalities = {
                'system': (sys_start, min(sys_end, kv_len)),
                'video': (video_start, min(video_end, kv_len)),
                'audio': (audio_start, min(audio_end, kv_len)),
                'language': (text_start, kv_len)
            }
            
            total_covered = 0
            for mod_name, (mod_start, mod_end) in modalities.items():
                if mod_end > mod_start:
                    total_covered += (mod_end - mod_start)
                elif mod_name == 'language' and mod_start < kv_len:
                    total_covered += (kv_len - mod_start)
            
            changes = {}
            for mod_name, (mod_start, mod_end) in modalities.items():
                if mod_end > mod_start:
                    total_before = text_attn_before_softmax[:, :, :, mod_start:mod_end].sum(dim=-1)
                    avg_before = total_before.mean().item()
                    
                    total_after_amp = text_attn_after_amp_softmax[:, :, :, mod_start:mod_end].sum(dim=-1)
                    avg_after_amp = total_after_amp.mean().item()
                    
                    total_after = text_attn_after[:, :, :, mod_start:mod_end].sum(dim=-1)
                    avg_after = total_after.mean().item()
                    
                    change = avg_after - avg_before
                    change_pct = (change / (avg_before + 1e-8)) * 100
                    
                    amp_change = avg_after_amp - avg_before
                    amp_change_pct = (amp_change / (avg_before + 1e-8)) * 100
                    
                    changes[mod_name] = {
                        'before': avg_before,
                        'after_amp': avg_after_amp,
                        'after': avg_after,
                        'change': change,
                        'change_pct': change_pct,
                        'amp_change': amp_change,
                        'amp_change_pct': amp_change_pct
                    }
            
            self._modality_changes.append({
                'layer': self.layer_idx,
                'q_len': q_len,
                'kv_len': kv_len,
                'phase': 'generation' if q_len > self.SYS_LEN + self.VIDEO_LEN + self.AUDIO_LEN else 'initial',
                'changes': changes
            })
    
    def get_modality_changes_summary(self):
        if not self._modality_changes:
            return None
        
        all_changes = {}
        for entry in self._modality_changes:
            for mod_name, mod_data in entry['changes'].items():
                if mod_name not in all_changes:
                    all_changes[mod_name] = {
                        'before': [],
                        'after': [],
                        'change': [],
                        'change_pct': []
                    }
                all_changes[mod_name]['before'].append(mod_data['before'])
                all_changes[mod_name]['after'].append(mod_data['after'])
                all_changes[mod_name]['change'].append(mod_data['change'])
                all_changes[mod_name]['change_pct'].append(mod_data['change_pct'])
        
        summary = {}
        for mod_name, data in all_changes.items():
            summary[mod_name] = {
                'avg_before': sum(data['before']) / len(data['before']),
                'avg_after': sum(data['after']) / len(data['after']),
                'avg_change': sum(data['change']) / len(data['change']),
                'avg_change_pct': sum(data['change_pct']) / len(data['change_pct']),
                'max_change': max(data['change']),
                'min_change': min(data['change'])
            }
        
        return summary
