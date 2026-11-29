# OCT Disease Classification for Referral Support

> **Project status:** Experimental image-classification study. This notebook is not a clinically validated referral system and must not be used to make patient-care decisions.

## 1. Project overview

This project investigates whether a neural network pretrained on ImageNet can classify Optical Coherence Tomography (OCT) images into four retinal-image categories:

- Choroidal neovascularisation (CNV)
- Diabetic macular oedema (DME)
- Drusen
- Normal

The research question currently configured in the notebook is:

> Can a neural network, pre-trained on ImageNet images, identify choroidal neovascularisation and diabetic macular edema to classify the patients as “urgent referrals”?

## 2. Repository structure

```text
Disease-Prediction-using-Image-Analysis/
├── data
│   ├── data_info.txt
├── results_cnv
│   ├── counts_cnv.csv
│   ├── data_table_cnv.md
│   ├── examples_cnv.png
│   ├── numbers_cnv.md
│   ├── twins_cnv.png
│   ├── worst_cnv.png
├── results_cnv_experiments
│   ├── resnet18_experiments
│   │   ├── resnet18_baseline
│   │   │   ├── seed_0
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_1
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_2
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── metrics_by_seed.csv
│   │   │   ├── metrics_mean_std.csv
│   │   ├── resnet18_class_weighted
│   │   │   ├── seed_0
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_1
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_2
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── metrics_by_seed.csv
│   │   │   ├── metrics_mean_std.csv
│   │   ├── resnet18_geometry
│   │   │   ├── seed_0
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_1
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_2
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── metrics_by_seed.csv
│   │   │   ├── metrics_mean_std.csv
│   │   ├── resnet18_comparison_all_completed.csv
│   ├── counts_cnv.csv
│   ├── data_table_cnv.md
│   ├── evaluation_protocol.txt
│   ├── examples_cnv.png
│   ├── twins_cnv.png
├── results_dme
│   ├── counts_dme.csv
│   ├── data_table_dme.md
│   ├── examples_dme.png
│   ├── numbers_dme.md
│   ├── twins_dme.png
│   ├── worst_dme.png
├── results_dme_experiments
│   ├── checkpoints
│   ├── confusion_matrices
│   │   ├── random_forest_seed0_validation.png
│   │   ├── random_forest_seed1_validation.png
│   │   ├── random_forest_seed2_validation.png
│   ├── plots
│   ├── predictions
│   │   ├── random_forest_seed0_validation_predictions.csv
│   │   ├── random_forest_seed1_validation_predictions.csv
│   │   ├── random_forest_seed2_validation_predictions.csv
│   ├── resnet18_experiments
│   │   ├── resnet18_baseline
│   │   │   ├── seed_0
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_1
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_2
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── metrics_by_seed.csv
│   │   │   ├── metrics_mean_std.csv
│   │   ├── resnet18_class_weighted
│   │   │   ├── seed_0
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_1
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_2
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── metrics_by_seed.csv
│   │   │   ├── metrics_mean_std.csv
│   │   ├── resnet18_geometry
│   │   │   ├── seed_0
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_1
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── seed_2
│   │   │   │   ├── metrics.json
│   │   │   │   ├── model_state_dict.pt
│   │   │   │   ├── test_confusion_matrix.png
│   │   │   │   ├── test_predictions.csv
│   │   │   │   ├── training_history.csv
│   │   │   │   ├── validation_predictions.csv
│   │   │   ├── metrics_by_seed.csv
│   │   │   ├── metrics_mean_std.csv
│   │   ├── resnet18_comparison_all_completed.csv
│   ├── counts_dme.csv
│   ├── data_table_dme.md
│   ├── evaluation_protocol.txt
│   ├── examples_dme.png
│   ├── twins_dme.png
├── results_urgent
│   ├── gradcam
│   │   ├── false_negative_1.png
│   │   ├── false_negative_2.png
│   │   ├── false_negative_3.png
│   │   ├── false_negative_4.png
│   │   ├── false_negative_5.png
│   │   ├── false_negatives.csv
│   │   ├── false_positive_1.png
│   │   ├── false_positive_2.png
│   │   ├── false_positive_3.png
│   │   ├── false_positive_4.png
│   │   ├── false_positive_5.png
│   │   ├── false_positive_triggers.csv
│   │   ├── false_positives.csv
│   │   ├── true_negative_1.png
│   │   ├── true_negative_2.png
│   │   ├── true_negative_3.png
│   │   ├── true_positive_1.png
│   │   ├── true_positive_2.png
│   │   ├── true_positive_3.png
│   ├── confusion_matrix.csv
│   ├── confusion_matrix.png
│   ├── selected_models.csv
│   ├── test_metrics.json
│   ├── test_referral_predictions.csv
├── .gitattributes
├── DiseaseReferral_cnv.ipynb
├── DiseaseReferral_cnv_experiment.ipynb
├── DiseaseReferral_dme.ipynb
├── DiseaseReferral_dme_experiment.ipynb
├── DiseaseReferral_urgent.ipynb
├── README.md
├── report.md
├── requirements.txt
├── tree.ipynb

```

The exact folder names and generated result files may vary depending on the dataset and notebook run.

## 3. Installation and execution

### Requirements

- **Run it:** The notebook writes a `requirements.txt` containing the installed versions of NumPy, PyTorch, and torchvision, plus scikit-learn, Matplotlib, Pillow, and Requests.

Install dependencies:

```bash
pip install -r requirements.txt
```

### Run in Google Colab
#### Running the individual notebooks for first general baseline and data understanding.
1. Open `DiseaseReferral_{focus}.ipynb` in Google Colab.
2. Make the dataset available at the configured path (exact size 5.39GB), or update the `YOUR DATA` configuration cell.
3. Set `DATA`, `SIZE`, `FOLDER`, `FOCUS`, and `PATIENT_ID` as appropriate.
4. Select a runtime with a GPU (T4 recommended) if available.
5. Run all cells.
6. Review the generated files in `results_{focus}/`.

#### Running the individual experiment notebooks for RestNet-18 scores.
1. Open `DiseaseReferral_{focus}_experminet.ipynb` in Google Colab.
2. Make the dataset available at the configured path (exact size 5.39GB), or update the `YOUR DATA` configuration cell.
3. Set `DATA`, `SIZE`, `FOLDER`, `FOCUS`, and `PATIENT_ID` as appropriate.
4. Select a runtime with a GPU (T4 recommended) if available.
5. Run all cells.
6. Review the generated files in `results_{focus}_experiments/`.

#### Running the individual notebook for final referral of urgent/non-urgent.
1. Open `DiseaseReferral_urgent.ipynb` in Google Colab.
2. Change the `TEST_DIR` path to where you want the final results. (results_urgent/ folder recommended)
3. Select a runtime with a GPU (T4 recommended) if available.
4. Run all cells.
5. Review the generated files in `results_{focus}/`.

*focus = "cnv","dme"

The notebook prints an approximate runtime of three minutes on a Colab T4 GPU; actual runtime depends on the environment, data, and download time.


