# Multimodal Emotion Recognition with Missing Sensor Robustness
CSE 473 Final Project, Kh Shafin Farhan, SUNY Buffalo

## Overview

Four-class emotion recognition (HAHV, LAHV, HALV, LALV) from EEG and peripheral physiological signals using Vision-Language Models, evaluated on the DEAP dataset with simulated sensor dropout.

## Files

- `step1_lora_finetuning_deap.ipynb` - LoRA fine-tuning of Llama 3.2 Vision 11B with leave-one-subject-out cross-validation across all 32 DEAP participants.
- `deap_milestone_figures.ipynb` - Zero-shot GPT-4o-mini evaluation and figure generation. Run after the fine-tuning notebook.
- `prompt_template.json` - System prompt used for both GPT-4o-mini and Llama inference.
- `sample_vlm_response.json` - Example GPT-4o-mini response for Participant 1, Trial 4 (true label: HALV).

## Requirements

- Google Colab Pro with an A100 GPU (40 GB VRAM)
- 60 GB free space on Google Drive
- DEAP preprocessed dataset (.dat files) at: `MyDrive/deap-dataset/data_preprocessed_python/`
- OpenAI API key (for `deap_milestone_figures.ipynb` only)
- Hugging Face account with access to the Llama 3.2 gated model

## Setup

Both notebooks install all dependencies in the first cell. No local installation is needed.

For `deap_milestone_figures.ipynb`, set your OpenAI API key in the configuration cell:

```python
client = OpenAI(api_key="YOUR_KEY_HERE")
```

For the fine-tuning notebook, authenticate with Hugging Face before running:

```
huggingface-cli login
```

## Running

### Fine-tuning

1. Open `step1_lora_finetuning_deap.ipynb` in Colab with an A100 GPU runtime.
2. Run all cells in order. Drive mounts automatically.
3. Fold results are saved to `MyDrive/lora_finetuning_results/loso_p{N}_results.json`.
4. If the session is interrupted, re-running Section 7 loads any previously saved folds.
5. To run a quick test before the full 32-fold run, set `QUICK_TEST_FOLDS = [1, 2]` in Section 6.

Estimated runtime: 9 GPU-hours on A100 for all 32 folds.

### Figure generation

1. Open `deap_milestone_figures.ipynb` in Colab. No GPU required.
2. Run Section 0 (setup), then the new JSON loader cell, then the figure cell.
3. Figures are saved to `MyDrive/milestone_figures/`.

## Key Configuration

Parameters in Section 1 of `step1_lora_finetuning_deap.ipynb`:

| Variable | Default | Description |
|---|---|---|
| `DEAP_DAT_PATH` | `/content/drive/MyDrive/deap-dataset/data_preprocessed_python` | Path to DEAP .dat files |
| `OUTPUT_DIR` | `/content/drive/MyDrive/lora_finetuning_results` | Where fold results are saved |
| `MODEL_NAME` | `meta-llama/Llama-3.2-11B-Vision-Instruct` | Base model |
| `LORA_RANK` | 8 | LoRA rank |
| `LORA_ALPHA` | 16 | LoRA alpha |
| `DROPOUT_RATE` | 0.3 | Sensor dropout rate during training |
| `N_EPOCHS` | 3 | Training epochs per fold |

## Notes

- All experiments use EEG and peripheral text only. DEAP face video was unavailable (distribution website offline).
- Class weights were defined in the config but not applied during training due to a SFTTrainer API limitation. This is the primary cause of HAHV/HALV class collapse in results.
- The test set for each LOSO fold is trials 5-24 of the held-out participant (20 trials). Trials 25-40 are excluded due to computational resource constraints.

## Figure Assets

Figures referenced in `final_paper.tex`:

- fig1_label_distribution, fig2_eeg_band_power, fig3_sensor_dropout, fig5_intersubject_variability, fig6_class_collapse, fig8_confidence_calibration, fig9_perclass_confidence, fig10_eeg_topography, fig_multi_participant, fig_loso_results, fig_dropout_ablation_finetuned

`fig7_dropout_degradation` is a milestone-era figure and is not used in the final paper. The final paper uses `fig_dropout_ablation_finetuned` for Figure 11.
