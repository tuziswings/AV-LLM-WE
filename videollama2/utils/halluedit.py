import os
import sys
import logging
import torch
import numpy as np
from copy import deepcopy
from tqdm import tqdm

logging.getLogger().setLevel(logging.INFO)


class HalluEdit:
    def __init__(self, model, tokenizer, ebd='mean', centering=False, top_k_ranks=2, 
                 edit_layer_range=None, random_dps=True, alpha=1):
        self.model = model
        self.tokenizer = tokenizer
        self.model.eval()
        
        self.alpha = alpha
        self.ebd = ebd
        self.random_dps = random_dps
        self.centering = centering
        self.top_k_ranks = top_k_ranks
        
        if hasattr(model, 'model'):
            base_model = model.model
        else:
            base_model = model
            
        self.D = base_model.config.hidden_size
        self.num_layers = base_model.config.num_hidden_layers
        self.E = model.lm_head
        
        self.lm_sep_idx = 2
        
        if edit_layer_range is None:
            self.edit_layer_range = np.arange(self.num_layers)
        else:
            self.edit_layer_range = edit_layer_range
        
        log_file = f'logit_lens_test_VideoLLaMA2.txt'
        self.f = open(log_file, 'w')
    
    @staticmethod
    def project_into_vocabulary(vector, E, tokenizer, top_k=20, bottom_k=-1):
        vector = vector.to(torch.float32).to('cuda')
        E = E.to(torch.float32).to('cuda')
        vocab_ranking = E(vector)
        sorted_token_ids = np.argsort(vocab_ranking.detach().cpu().numpy())[::-1]
        
        if bottom_k == -1:
            sorted_tokens = [tokenizer.decode(x).strip() for x in sorted_token_ids[:top_k]]
        else:
            sorted_tokens = [tokenizer.decode(x).strip() for x in sorted_token_ids[-bottom_k:][::-1]]
        return sorted_tokens
    
    def _get_difference_matrix(self, pos_data, neg_data):
        if isinstance(pos_data, list):
            raise NotImplementedError("Real-time embedding calculation not implemented for VideoLLaMA2")
        else:
            if pos_data.dim() == 4:
                non_preferred_sent_embs = pos_data.squeeze(2).permute(1, 0, 2)
                preferred_sent_embs = neg_data.squeeze(2).permute(1, 0, 2)
            elif pos_data.dim() == 3:
                non_preferred_sent_embs = pos_data.permute(1, 0, 2)
                preferred_sent_embs = neg_data.permute(1, 0, 2)
            else:
                raise ValueError(f"Unexpected tensor shape: {pos_data.shape}, expected 3D or 4D")
        
        difference_matrix = (preferred_sent_embs - non_preferred_sent_embs) / 2
        
        del non_preferred_sent_embs
        
        if self.centering:
            for layer_num in range(difference_matrix.shape[0]):
                d = difference_matrix[layer_num].to(torch.float32)
                pref = deepcopy(preferred_sent_embs[layer_num].to(torch.float32))
                
                u, s, vt = torch.linalg.svd(pref, full_matrices=False)
                projection_vector = vt[0].unsqueeze(dim=-1)
                
                sorted_tokens = self.project_into_vocabulary(
                    projection_vector.squeeze(), self.E.cpu(), self.tokenizer, top_k=10
                )
                self.f.write(f'Layer {layer_num} - mu: {" | ".join([x for x in sorted_tokens])}\n')
                
                P = projection_vector @ projection_vector.T
                I = torch.eye(projection_vector.shape[0]).to(pref.device)
                
                d = d @ (I - self.alpha * P)
                difference_matrix[layer_num] = d.to(difference_matrix[layer_num].dtype)
        
        return difference_matrix
    
    def get_edit_features(self, pos_data, neg_data, include_up_proj=False):
        difference_matrix = self._get_difference_matrix(pos_data, neg_data)
        edit_features = {}
        
        if hasattr(self.model, 'model'):
            state_dict = self.model.model.state_dict()
        else:
            state_dict = self.model.state_dict()
        
        for key in state_dict:
            if 'weight' not in key or 'mlp' not in key:
                continue
            if 'mm_projector' in key or 'vision_tower' in key or 'audio_tower' in key:
                continue
            if 'gate_proj' in key:
                continue
            
            is_down_proj = 'down_proj' in key
            is_up_proj = 'up_proj' in key
            if not is_down_proj and not is_up_proj:
                continue
            if is_up_proj and not include_up_proj:
                continue
            
            parts = key.split('.')
            try:
                layer_idx = None
                for i, part in enumerate(parts):
                    if part == 'layers' and i + 1 < len(parts):
                        layer_idx = int(parts[i + 1])
                        break
                
                if layer_idx is not None:
                    edit_features[key] = difference_matrix[layer_idx]
            except (ValueError, IndexError):
                continue
        
        return edit_features
    
    def svd_on_edit_features(self, edit_features):
        svd = {}
        for key in edit_features:
            M = edit_features[key].to(torch.float32)
            u, s, vt = torch.linalg.svd(M.cuda(), full_matrices=False)
            svd[key] = {'u': u.cpu(), 's': s.cpu(), 'v': vt.T.cpu()}
        return svd
    
    def find_p_hallu(self, svd):
        hallu_subspace = {}
        
        for key in svd.keys():
            parts = key.split('.')
            layer_num = None
            for i, part in enumerate(parts):
                if part == 'layers' and i + 1 < len(parts):
                    layer_num = int(parts[i + 1])
                    break
            
            if layer_num is None or layer_num not in self.edit_layer_range:
                continue
            
            self.f.write(f'Calculating hallu subspace for: {key}\n')
            
            singular_vectors = svd[key]['v']
            hallu_rank_list = np.arange(self.top_k_ranks)
            
            p_hallu = torch.zeros(self.D, self.D)
            for r in hallu_rank_list:
                singular_vector = singular_vectors[:, r].unsqueeze(dim=1)
                p_hallu += singular_vector @ singular_vector.T
                
                sorted_tokens = self.project_into_vocabulary(
                    singular_vector.squeeze(), self.E.cpu(), self.tokenizer, top_k=10
                )
                self.f.write(f'Layer {layer_num} - rank{r}: {" | ".join([x for x in sorted_tokens])}\n')
            
            hallu_subspace[key] = p_hallu
        
        return hallu_subspace
    
    def edit_model(self, hallu_subspace, edit_keys=True, edit_values=True, layer_range=None, edit_strength=1.0):
        assert edit_keys or edit_values, 'At least one of edit_keys or edit_values should be True'
        
        if layer_range is None:
            layer_range = self.edit_layer_range
        
        if hasattr(self.model, 'model'):
            edited_state_dict = self.model.model.state_dict()
            base_model = self.model.model
        else:
            edited_state_dict = self.model.state_dict()
            base_model = self.model
        
        for key in edited_state_dict:
            hallu_key = key
            if hallu_key not in hallu_subspace and 'up_proj' in hallu_key:
                hallu_key = hallu_key.replace('up_proj', 'down_proj')
            if hallu_key not in hallu_subspace:
                continue

            parts = key.split('.')
            layer_num = None
            for i, part in enumerate(parts):
                if part == 'layers' and i + 1 < len(parts):
                    layer_num = int(parts[i + 1])
                    break
            
            if layer_num is None or layer_num not in layer_range:
                continue
            
            Null_space = torch.eye(self.D) - hallu_subspace[hallu_key]
            Null_space = Null_space.to(edited_state_dict[key].device).to(base_model.dtype)
            
            weight = edited_state_dict[key]
            weight = weight.T
            
            if edit_values and 'down_proj' in key:
                projected_weight = weight @ Null_space
            elif edit_keys and 'up_proj' in key:
                projected_weight = Null_space @ weight
            else:
                continue
            
            if edit_strength < 1.0:
                modified_weight = (1.0 - edit_strength) * weight + edit_strength * projected_weight
            else:
                modified_weight = projected_weight
            
            if torch.isnan(modified_weight).any() or torch.isinf(modified_weight).any():
                logging.error(f'Module {key} has NaN or Inf after editing! Using original weight.')
                modified_weight = weight
            
            modified_weight = modified_weight.T
            edited_state_dict[key] = modified_weight.to(edited_state_dict[key].device).contiguous()
        
        if hasattr(self.model, 'model'):
            self.model.model.load_state_dict(edited_state_dict, assign=True)
            return self.model
        else:
            self.model.load_state_dict(edited_state_dict, assign=True)
            return self.model
    
    def setup_for_edits(self, pos_data, neg_data, include_up_proj=False):
        edit_features = self.get_edit_features(pos_data, neg_data, include_up_proj=include_up_proj)
        svd = self.svd_on_edit_features(edit_features)
        del edit_features
        self.hallu_subspace = self.find_p_hallu(svd)
        del svd
        torch.cuda.empty_cache()
    
    def apply_edit_end_to_end(self, pos_data, neg_data, edit_keys=True, edit_values=True, layer_range=None, edit_strength=1.0):
        self.setup_for_edits(pos_data, neg_data, include_up_proj=edit_keys)
        edited_model = self.edit_model(self.hallu_subspace, edit_keys, edit_values, layer_range, edit_strength)
        torch.cuda.empty_cache()
        return edited_model

