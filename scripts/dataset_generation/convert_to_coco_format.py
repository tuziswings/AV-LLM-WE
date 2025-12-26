import json
import argparse
from tqdm import tqdm


def convert_to_coco_format(input_file, output_gt_file, output_pred_file):
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    images = []
    annotations = []
    predictions = []
    
    for idx, item in enumerate(tqdm(data, desc="Converting to COCO format")):
        video_id = item.get('id', '').replace('.mp4', '')
        if not video_id:
            video_id = f"video_{idx}"
        
        try:
            video_id_num = int(video_id)
        except ValueError:
            video_id_num = idx + 1
        
        image_id = video_id_num
        
        if not any(img['id'] == image_id for img in images):
            images.append({
                "id": image_id,
                "file_name": item.get('id', f"{video_id}.mp4")
            })
        
        answer = item.get('answer', '')
        if answer:
            annotations.append({
                "image_id": image_id,
                "id": len(annotations) + 1,
                "category_id": 1,
                "caption": answer
            })
        
        pred = item.get('pred', '')
        if pred:
            predictions.append({
                "image_id": image_id,
                "id": len(predictions) + 1,
                "caption": pred
            })
    
    gt_coco = {
        "info": {
            "description": "AVH-Bench Video Captioning Dataset",
            "url": "",
            "version": "1.0",
            "year": 2024,
            "contributor": "AVCD",
            "date_created": "2024-01-01"
        },
        "licenses": [
            {
                "id": 1,
                "name": "Unknown",
                "url": ""
            }
        ],
        "images": images,
        "annotations": annotations,
        "categories": [
            {
                "id": 1,
                "name": "caption",
                "supercategory": "caption"
            }
        ]
    }
    
    with open(output_gt_file, 'w', encoding='utf-8') as f:
        json.dump(gt_coco, f, indent=2, ensure_ascii=False)
    
    with open(output_pred_file, 'w', encoding='utf-8') as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)
    
    print(f"Conversion completed: {len(images)} videos, {len(annotations)} annotations, {len(predictions)} predictions")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-file", type=str, required=True)
    parser.add_argument("--output-gt-file", type=str, default=None)
    parser.add_argument("--output-pred-file", type=str, default=None)
    
    args = parser.parse_args()
    
    if args.output_gt_file is None:
        args.output_gt_file = args.input_file.replace('.json', '_gt_coco.json')
    if args.output_pred_file is None:
        args.output_pred_file = args.input_file.replace('.json', '_pred_coco.json')
    
    convert_to_coco_format(args.input_file, args.output_gt_file, args.output_pred_file)

