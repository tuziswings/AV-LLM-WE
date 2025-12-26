import json
import argparse
from tqdm import tqdm

try:
    import spacy
    nlp = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except (OSError, ImportError):
    SPACY_AVAILABLE = False
    nlp = None

NON_NOUN_WORDS = {
    'a', 'an', 'the',
    'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'up', 'about', 'into', 'through', 'during', 'including', 'against', 'among', 'throughout', 'despite', 'towards', 'upon', 'concerning', 'to', 'of', 'in', 'for', 'on', 'at', 'by', 'about', 'like', 'through', 'over', 'before', 'between', 'after', 'since', 'without', 'under', 'within', 'along', 'following', 'across', 'behind', 'beyond', 'plus', 'except', 'but', 'up', 'out', 'off', 'away', 'back', 'down', 'aboard', 'around', 'as', 'because', 'before', 'below', 'beneath', 'beside', 'besides', 'between', 'beyond', 'but', 'concerning', 'considering', 'despite', 'down', 'during', 'except', 'excepting', 'excluding', 'following', 'from', 'in', 'inside', 'into', 'like', 'minus', 'near', 'of', 'off', 'on', 'onto', 'opposite', 'outside', 'over', 'past', 'per', 'plus', 'regarding', 'round', 'save', 'since', 'than', 'through', 'to', 'toward', 'towards', 'under', 'underneath', 'unlike', 'until', 'unto', 'up', 'upon', 'versus', 'via', 'with', 'within', 'without',
    'i', 'you', 'he', 'she', 'it', 'we', 'they', 'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its', 'our', 'their', 'mine', 'yours', 'hers', 'ours', 'theirs',
    'is', 'am', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'will', 'would', 'shall', 'should', 'may', 'might', 'must', 'can', 'could',
    'and', 'or', 'but', 'nor', 'for', 'so', 'yet',
    'this', 'that', 'these', 'those',
}

def get_uncertain_objects(pred_text, noun_tokens, uncertainty_list, threshold_ratio=1.0):
    if not noun_tokens or not pred_text:
        return []
    
    if not uncertainty_list:
        return [token.strip('.,!?;:()[]{}"\'') for token in noun_tokens if token.strip('.,!?;:()[]{}"\'')]
    
    mean_uncertainty = sum(uncertainty_list) / len(uncertainty_list) if uncertainty_list else 0
    threshold = mean_uncertainty * threshold_ratio
    
    words = pred_text.split()
    
    if SPACY_AVAILABLE and nlp is not None:
        doc = nlp(pred_text)
        nouns_in_text = set()
        for token in doc:
            if token.pos_ in ['NOUN', 'PROPN'] and token.is_alpha and not token.is_stop:
                nouns_in_text.add(token.text.lower())
    
    uncertain_objects = []
    
    for noun_token in noun_tokens:
        noun_clean = noun_token.strip('.,!?;:()[]{}"\'')
        if not noun_clean:
            continue
        
        noun_lower = noun_clean.lower()
        
        if noun_lower in NON_NOUN_WORDS:
            continue
        
        if SPACY_AVAILABLE and nlp is not None:
            if noun_lower not in nouns_in_text:
                continue
        
        word_uncertainties = []
        for i, word in enumerate(words):
            word_clean = word.strip('.,!?;:()[]{}"\'')
            if word_clean.lower() == noun_lower and i < len(uncertainty_list):
                word_uncertainties.append((i, uncertainty_list[i]))
        
        if word_uncertainties:
            max_uncertainty = max(unc[1] for unc in word_uncertainties)
            if max_uncertainty >= threshold:
                uncertain_objects.append(noun_clean)
        else:
            uncertain_objects.append(noun_clean)
    
    return uncertain_objects

def main(args):
    results = []
    with open(args.input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                results.append(json.loads(line))
    
    output_results = []
    
    for result in tqdm(results, desc="Extracting uncertain objects"):
        output_item = {
            'id': result.get('id', ''),
            'question': result.get('question', ''),
            'answer': result.get('answer', ''),
            'pred': result.get('pred', ''),
            'co_objects': result.get('co_objects', [])
        }
        
        noun_tokens = result.get('noun_tokens', [])
        uncertainty_list = result.get('uncertainty', [])
        pred_text = result.get('pred', '')
        
        if noun_tokens and pred_text:
            uncertain_objects = get_uncertain_objects(pred_text, noun_tokens, uncertainty_list, threshold_ratio=args.uncertainty_threshold)
            output_item['uncertain_objects'] = uncertain_objects
        else:
            output_item['uncertain_objects'] = []
        
        output_results.append(output_item)
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        for result in output_results:
            json_str = json.dumps(result, ensure_ascii=False, separators=(',', ':'))
            f.write(json_str + '\n')
    
    print(f"Completed: {len(output_results)} entries, {sum(1 for r in output_results if r.get('uncertain_objects'))} with uncertain_objects")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, default="./results/vanilla_AVH_cap_uncertainty_noun_ind_with_co_objects.json")
    parser.add_argument("--output-file", type=str, default="./results/vanilla_AVH_cap_simplified.json")
    parser.add_argument("--uncertainty-threshold", type=float, default=1.0)
    
    args = parser.parse_args()
    
    main(args)

