# Attention Amplification

* `--use-vaf` should be set `True`.
* Default set-up is to enhance both **video** and **audio**, so if you want to deactivate enhance on certain modality, you should set `--no-visual-enhance` or `--no-audio-enhance`.

```bash
python videollama2/inference/vaf/inference_AVH_cap_vaf.py --model-path ./output/20251125_lurestyle_8_16_27_1.0/VideoLLaMA2-top8-16-27-cap --question-file ./json/AV_Captioning.json --output-file ./results/edited_videollama2_16-27-1.0-rank8-AVH_cap_vaf.json --use-vaf 
```

```

```
