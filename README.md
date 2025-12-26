# Weight Editing in VideoLLaMa2

## 1. Set up

### Environment

Follow the [VideoLLaMA2 repository](https://github.com/DAMO-NLP-SG/VideoLLaMA2) setup guide (**audio-visual branch**)…

* Model weight location in the server:

  ```bash
  /home/data/vgilab/sueyeon/VideoLLaMA2.1-7B-AV
  ```
* Conda environment detail

  ```bash
  /home/data/vgilab/sueyeon/avcd_env.txt
  ```

## 2. Weight Editing

### Extract activations

```bash
python videollama2/utils/extract_activations_AVH_cap.py --ebd mean
```

* LURE-style(paired set) location:

  ```bash
  1. AVCDsyk/json/AV_Captioning_with_h_label.json
  2. AVCDsyk/json/AV_Captioning_with_co_objects_gpt4o.json
  …
  ```

### Model edit

```bash
python videollama2/utils/model_edit.py --device cuda:2 --alpha 1.0 --top-k-ranks 8 --save-model-dir output/20251125_lurestyle_8_16_27_1.0/VideoLLaMA2-top8-16-27-cap
```

### Inference AVH-cap

Make sure `--use-AVCD` option is set to `False`.

```bash
python videollama2/inference/inference_AVH_cap.py --model-path ./output/20251125_lurestyle_8_16_27_1.0/VideoLLaMA2-top8-16-27-cap --question-file ./json/AV_Captioning.json --output-file ./results/edited_videollama2_16-27-1.0-rank8-AVH_cap.json 
```

## 3. Evaluation

For **deterministic evaluation**, GPT version is set to gpt-3.5-turbo-1106.

Please follow default evaluation setting(arguments) in the `videollama2/eval/eval_caption.py`

```bash
python videollama2/eval/eval_caption.py --pred-path results/20251125_lurestyle_codex_8_16_27_1.0_AVH_cap.json --output-dir results/eval_captions/20251125_lurestyle_codex_8_16_27_1.0_AVH_cap_eval_caption_gpt3.5t_instruct.json --api-key [OpenAI key] --model gpt-3.5-turbo-1106
```
