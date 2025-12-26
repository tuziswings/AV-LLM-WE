import os
import ast
import json
import time
import argparse
import traceback
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI


def interaction(message_text, model_name="gpt-3.5-turbo", temperature=0, seed=None):
    params = {
        "model": model_name,
        "messages": message_text,
        "temperature": temperature,
        "max_tokens": 2000,
        "top_p": 1,
    }
    
    if seed is not None:
        params["seed"] = seed
    
    response = client.chat.completions.create(**params)
    
    return response.choices[0].message.content.strip()

def prompt_gpt(question, answer, pred, key, qa_set, output_dir, model_name="gpt-3.5-turbo", temperature=0, seed=None):
    key_clean = key.split("/")[-1]
    file_name = os.path.join(output_dir, key_clean + ".json")
    
    message = [
                    {
                        "role": "system",
                        "content": 
                            "You are an intelligent chatbot designed for evaluating the factual accuracy of generative outputs for video-based question-answer pairs. "
                            "Your task is to compare the predicted answer with these correct answers and determine if they are factually consistent. Here's how you can accomplish the task:"
                            "------"
                            "##INSTRUCTIONS: "
                            "- Focus on the factual consistency between the predicted answer and the correct answer. The predicted answer should not contain any misinterpretations or misinformation.\n"
                            "- The predicted answer must be factually accurate and align with the video content.\n"
                            "- Consider synonyms or paraphrases as valid matches.\n"
                            "- Evaluate the factual accuracy of the prediction compared to the answer."
                    },
                    {
                        "role": "user",
                        "content":
                            "Please evaluate the following video-based question-answer pair:\n\n"
                            f"Question: {question}\n"
                            f"Correct Answers: {answer}\n"
                            f"Predicted Answer: {pred}\n\n"
                            "Provide your evaluation only as a factual accuracy score where the factual accuracy score is an integer value between 0 and 5, with 5 indicating the highest level of factual consistency. "
                            "Please generate the response in the form of a Python dictionary string with keys 'score', where its value is the factual accuracy score in INTEGER, not STRING."
                            "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. "
                            "For example, your response should look like this: {'score': 4.8}."
                    }
    ]
    completion = interaction(message, model_name=model_name, temperature=temperature, seed=seed)
    response_message = completion
    response_dict = ast.literal_eval(response_message)
    
    result_qa_pair = [response_dict, qa_set]
    print("response dict", result_qa_pair)
    
    with open(file_name, "w") as f:
        json.dump(result_qa_pair, f)
    
    return True

def annotate(task_arg):
    prediction_set, caption_files, output_dir, args = task_arg
    model_name = getattr(args, 'model', 'gpt-3.5-turbo')
    temperature = getattr(args, 'temperature', 0)
    seed = getattr(args, 'seed', None)

    for file in tqdm(caption_files):
        key = file[:-5]
        
        qa_set = prediction_set[key]
        question = qa_set['q']
        answer = qa_set['a']
        pred = qa_set['p']

        try:
            prompt_gpt(question, answer, pred, key, qa_set, output_dir, 
                      model_name=model_name, temperature=temperature, seed=seed)
        except Exception as e:
            try:
                prompt_gpt(question, answer, pred[:50], key, qa_set, output_dir, 
                          model_name=model_name, temperature=temperature, seed=seed)
            except Exception as e2:
                print(f"Error processing {key}: {e2}")
                traceback.print_exc()

    time.sleep(1)

def main(args):

    file = open(args.pred_path)
    items = file.readlines()
    new_pred_contents = []
    for i in items:
        line = i.strip()
        if not line:
            continue
        try:
            line = line.replace('NaN', 'null').replace('Infinity', 'null').replace('-Infinity', 'null')
            new_pred_contents.append(json.loads(line))
        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse line: {line[:100]}... Error: {e}")
            continue

    id_list = [x['id'] for x in new_pred_contents]
    caption_files=[]
    cap_files=[]

    for id in id_list:
        key = id.split("/")[-1]
        count=0
        while key in cap_files:
            key += str(count)
            count+=1
            if key not in cap_files:
                break
        caption_files.append(f"{key}.json" )
        cap_files.append(key)

    output_dir = args.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    prediction_set = {}
    
    for sample in new_pred_contents:
        count=0
        id = sample['id']
        question = sample['question']
        answer = sample['answer']
        pred = sample['pred']
        qa_set = {"q": question, "a": answer, "p": pred}
        key2 = id.split("/")[-1]
        while key2 in list(prediction_set.keys()):
            key2 += str(count)
            count+=1
            if key2 not in list(prediction_set.keys()):
                break
        prediction_set[key2] = qa_set

    num_tasks = args.num_tasks

    try:
        incomplete_files = caption_files
        print(f"Processing {len(incomplete_files)} files")

        if len(incomplete_files) <= num_tasks:
            num_tasks = 1

        part_len = len(incomplete_files) // num_tasks
        all_parts = [incomplete_files[i:i + part_len] for i in range(0, len(incomplete_files), part_len)]
        task_args = [(prediction_set, part, args.output_dir, args) for part in all_parts]

        with ThreadPoolExecutor(max_workers=args.num_tasks) as executor:
            list(tqdm(executor.map(annotate, task_args), total=len(task_args)))

    except Exception as e:
        print(f"Error: {e}")
        traceback.print_exc()

    def combine_json(file_name):
        file_path = os.path.join(output_dir, file_name)
        try:
            with open(file_path, "r", encoding='utf-8') as json_file:
                content = json.load(json_file)
                return (file_name[:-5], content)
        except json.JSONDecodeError as e:
            try:
                with open(file_path, "r", encoding='utf-8') as json_file:
                    first_line = json_file.readline().strip()
                    if first_line:
                        content = json.loads(first_line)
                        return (file_name[:-5], content)
            except:
                pass
            print(f"Warning: Failed to parse JSON file {file_name}: {e}")
            return (file_name[:-5], None)
        except Exception as e:
            print(f"Error reading {file_name}: {e}")
            return (file_name[:-5], None)

    files = [f for f in os.listdir(output_dir) 
             if os.path.isfile(os.path.join(output_dir, f)) and f.endswith('.json')
             and not f.startswith('incorrect_samples_stats_')
             and not f.startswith('all_samples_with_scores')
             and not f.startswith('incorrect_samples_threshold_')]

    with ThreadPoolExecutor(max_workers=64) as executor:
        combined_contents = list(tqdm(executor.map(combine_json, files), total=len(files)))
      
    score_sum = 0
    count = 0
    incorrect_samples = []
    all_samples = []
    
    incorrect_threshold = getattr(args, 'incorrect_threshold', 3)
    
    for key, result in tqdm(combined_contents):
        if result is None:
            continue
        if not isinstance(result, list) or len(result) < 2:
            print(f"Warning: Invalid result format for '{key}', skipping")
            continue
        if not isinstance(result[0], dict):
            print(f"Warning: result[0] is not a dict for '{key}', skipping")
            continue
        if 'score' not in result[0]:
            print(f"Warning: 'score' key not found in result[0] for '{key}', skipping")
            continue
        
        count += 1
        try:
            score_match = result[0]['score']
            score = int(score_match)
            score_sum += score
            
            original_sample = None
            for sample in new_pred_contents:
                sample_id = sample['id'].split("/")[-1]
                if sample_id == key or sample_id in key:
                    original_sample = sample.copy()
                    break
            
            if original_sample:
                sample_with_score = {
                    'id': original_sample.get('id', key),
                    'question': original_sample.get('question', result[1].get('q', '')),
                    'answer': original_sample.get('answer', result[1].get('a', '')),
                    'pred': original_sample.get('pred', result[1].get('p', '')),
                    'score': score
                }
                if 'log_probs' in original_sample:
                    sample_with_score['log_probs'] = original_sample['log_probs']
                if 'uncertainty' in original_sample:
                    sample_with_score['uncertainty'] = original_sample['uncertainty']
                if 'mean_uncertainty' in original_sample:
                    sample_with_score['mean_uncertainty'] = original_sample['mean_uncertainty']
                
                all_samples.append(sample_with_score)
                
                if score < incorrect_threshold:
                    incorrect_samples.append(sample_with_score)
        except Exception as e:
            print(f"Error processing file '{key}': {e}")
            traceback.print_exc()
            continue
    average_score = score_sum / count if count > 0 else 0

    print("Average score for correctness:", average_score)
    print(f"Total samples: {count}")
    print(f"Incorrect samples (score < {incorrect_threshold}): {len(incorrect_samples)}")
    
    all_samples_output_path = os.path.join(output_dir, "all_samples_with_scores.json")
    with open(all_samples_output_path, 'w', encoding='utf-8') as f:
        for sample in all_samples:
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")
    print(f"Saved {len(all_samples)} total samples with scores to: {all_samples_output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="question-answer-generation-using-gpt")
    parser.add_argument("--pred-path", required=False, default="filepath.json")
    parser.add_argument("--output-dir", required=False, default="./results/eval_captions",help="The path to save annotation json files.")
    parser.add_argument("--num-tasks", required=False,default=1, type=int, help="Number of splits.")
    parser.add_argument("--api-key", required=True, type=str)
    parser.add_argument("--incorrect-threshold", type=int, default=3, 
                       help="Score threshold for considering a sample as incorrect (default: 3, meaning score < 3 is incorrect)")
    parser.add_argument("--model", type=str, default="gpt-4o",
                       choices=["gpt-3.5-turbo", "gpt-4-turbo", "gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo-1106"])
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    client = OpenAI(
    api_key=args.api_key,
    )


    main(args)
