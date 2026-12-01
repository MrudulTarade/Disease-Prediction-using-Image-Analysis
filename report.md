# OCT Disease Classification for Referral Support using pretrained neural networks.

**Biomedical Image Analysis · M.Sc. Applied Data Science and AI · SRH University Munich · Winter semester 2026/27**
**Author(s):** Mrudul Tarade · **Repository:** https://github.com/MrudulTarade/Disease-Prediction-using-Image-Analysis.git · **Date:** 17-11-2026

## Abstract

This project investigates whether a neural network pretrained on ImageNet can classify Optical Coherence Tomography (OCT) images into four retinal-image categories:

- Choroidal neovascularisation (CNV)
- Diabetic macular oedema (DME)
- Drusen
- Normal

The research question currently configured in the notebook is:

> Can a neural network, pre-trained on ImageNet images, identify choroidal neovascularisation and diabetic macular edema to classify the patients as “urgent referrals”?

The system demonstrates a promising ability to detect urgent cases, with sensitivity of 98.2%, but its specificity of 68.8% highlights a significant opportunity for improvement. The precise causes of the 156 false positives cannot be established from the confusion matrix alone; they require examination of individual predictions, disease-specific errors and corresponding OCT images.

## 1 · The biomedical problem (15 %, with section 2)

- **Clinical question:** Can a neural network, pre-trained on ImageNet images, identify choroidal neovascularisation and diabetic macular edema to classify the patients as "urgent referrals"?
- **Task type:** The task includes classification of OCT scans, where an image/scan of a patient is sent to the neural network to classify it in 2 classes, urgent-referral and non-urgent-referral.
- **Why it is hard:** 
    - The dataset doesn't have a validation set.
    - Class imbalance exists, but the test data is balanced.
    - 556 images are present in the training dataset which are identical to the test dataset. 
    - 444 patients are present in both training and testing data when verified using patient ID.
    - Some patient IDs can also be seen present in multiple classes.
    - Identical names but different images across splits exist.

## 2 · The data (15 %, with section 1)

| | |
|---|---|
| Source, version, download date | Data Source: https://data.mendeley.com/datasets/rscbjbr9sj/2 ; Paper: https://www.cell.com/cell/fulltext/S0092-8674(18)30154-5?_returnURL=https%3A%2F%2Flinkinghub.elsevier.com%2Fretrieve%2Fpii%2FS0092867418301545%3Fshowall%3Dtrue#fig2 ; version 2 ; downloaded on 18-11-2026 ; DOI : 10.17632/rscbjbr9sj.2  |
| Licence | CC BY 4.0 ; The files associated with this dataset are licensed under a Creative Commons Attribution 4.0 International licence. You can share, copy and modify this dataset so long as you give appropriate credit, provide a link to the CC BY license, and indicate if changes were made, but you may not do so in a way that suggests the rights holder has endorsed you or your use of the dataset. Note that further permission may be required for any content within the dataset that is identified as belonging to a third party. |
| Modality | Optical Coherence Tomography (OCT) images of the retina |
| Size | 83,193 images, used at 128 × 128 pixels |
| Labels: who made them | First labelled according to recent diagnosis, then labelled in 4 tiers. |
| Labels: agreement | Labels that passed through tiers, with final TRUE LABEL from 2 retinal specialists |
| Classes or targets | `cnv 45.3% of training`, `dme 13.8% of training`, `drusen 10.5% of training`, `normal 30.4% of training` |
| Splits | training / validation(created) / testing ; randomized patient IDs exist |
| Preprocessing | Converting to RGB, Resizing to 128 x 128, Pixel normalization |
| Quality checks | Duplicates found and removed from training datasets, Patient IDs found identical between sets and classes although it is kept as it is, not to compromise the training volume. |
| Shared with Deep Learning? | NO |

![Examples from the dataset](results_cnv\examples_cnv.png)

## 3 · Experimental design (15 %)

- **The floor:** always say 'cnv' -> 25.0% of the test images right, and 100% of the 'cnv' images found.
- **Classical baseline:** 
    - baseline (color,brightness feature + random forest): accuracy 58.9%, cnv found 96.8%
    - baseline (color,brightness feature + random forest): accuracy 58.9%, dme found 20.4%

- **Deep-learning model:** An ImageNet-pretrained ResNet-18 architecture was used for two-dimensional OCT image classification. The pretrained backbone was frozen to retain learned visual features, while a binary classification head was trained separately for CNV and DME detection. Binary cross-entropy with logits was used as the loss function, with class weighting investigated to address class imbalance. Dice loss was not considered because the task involves image classification rather than segmentation.

- **Augmentation:** Geometric augmentation was applied through small rotations and translations to simulate plausible variations in patient positioning and OCT image acquisition. These transformations were kept conservative to preserve clinically relevant retinal structures and were applied exclusively to training images. Intensity-based and combined augmentation were excluded due to the computational time required to process the large dataset across multiple training runs.

- **Comparisons:** The baseline ResNet model was compared against configurations incorporating class weighting and geometric augmentation independently. Consistent data splits, model architecture, optimizer, and training budget were maintained to isolate the effect of each modification. Each configuration was evaluated across three random seeds to assess performance stability and reproducibility. The experimental scope was limited to these configurations due to computational constraints associated with the large dataset.

## 4 · Implementation and reproducibility (25 %)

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

- **Seeds, hardware, training time:** 3 Seeds, NVIDIA 48GB GPU, around 20 - 30 minutes for baseline and final referral, ~20 Hrs for the experiment notebooks.

- **Where the results come from:** `DiseaseReferral_{focus}.ipynb` creates the baseline and data exploration results in `results_{focus}`(Including the example images). Similarly, `DiseaseReferral_{focus}_experiments.ipynb` creates the Network model and it's experiment results in `results_{focus}_experiments`. Finally, `DiseaseReferral_urgent.ipynb` fetches the best configuration model to give final eferral results in `results_urgent`(Including the Grad-CAM images).

## 5 · Evaluation, validation and critical analysis (15 %)
## CNV results
| Setting | AUROC mean | ± spread | seeds |
|---|---|---|---|
| floor always 'cnv' | 25.0% (accuracy) | - | - |
| Random Forest | 58.9% (accuracy) | - | - |
| RestNet-18 baseline | 0.98576 | 0.0002 | [0, 1, 2] |
| + Class weighting | 0.9853 | 0.0002 | [0, 1, 2] |
| + Geometric Augmentation | 0.9876 | 0.0006 | [0, 1, 2] |

## DME
| Setting | AUROC mean | ± spread | seeds |
|---|---|---|---|
| floor always 'cnv' | 25.0% (accuracy) | - | - |
| Random Forest | 58.9% (accuracy) | - | - |
| RestNet-18 baseline | 0.9775 | 0.0008 | [0, 1, 2] |
| + Class weighting | 0.9790 | 0.0005 | [0, 1, 2] |
| + Geometric Augmentation | 0.9772 | 0.0008 | [0, 1, 2] |

## Final Combined Prediction model 
| Disease | configuration | mean_val_auroc | seed | seed_val_auroc | threshold |
|---|---|---|---|---|---|
| cnv | resnet18_geometry | 0.9693949346372909 | 2 | 0.9695617161838648 | 0.5120362043380737 |
| dme | resnet18_geometry | 0.9402115652344168 | 2 | 0.9405670946360852 | 0.1433979719877243 |

Urgent referral accuracy: **83.50%** (835/1000)
Sensitivity: 98.20% | Specificity: 68.80%
Missed urgent images: 9 | Unnecessary urgent flags: 156

- **Metrics that fit the task:** Sensitivity, specificity and AUROC were selected as the primary evaluation metrics because the task involves disease classification for urgent referral. Sensitivity is particularly important for minimizing missed disease cases, while specificity measures the ability to avoid unnecessary referrals. Accuracy, precision and F1-score were considered complementary metrics.

- **Worst cases:** ![Confusion Matrix](results_urgent\confusion_matrix.png)
    - Our final referral system predicts an urgent referral whenever either the CNV or DME classifier produces a positive prediction. Even if one classifier correctly identifies an image as negative, a false positive from the other classifier is sufficient to trigger an unnecessary urgent referral.

- **Ceiling:** An inter-annotator agreement score or independent expert performance estimate was not available. Therefore, a human-level performance ceiling could not be established for this study.

- **Test set:** Model configurations were selected using validation AUROC, with classification thresholds determined from validation predictions. The supplied test set was used **to evaluate individual models and the final combined urgent referral system**. No external dataset was used for evaluation.

- **Limitations:** The results are limited to the supplied OCT dataset and do not establish generalization across different scanners, hospitals or patient populations. Although near-duplicate images were removed from the training data, patient-level independence could not be fully established.

**Note:** Because CNV and DME are urngent conditions, we are considering the models performance for only those two as the target variables and DRUSEN/NORMAL are for training the models properly.

## 6 · Explainability, ethics and clinical responsibility (5 %)

- **False Positive**
    ![False Positive](results_urgent\gradcam\false_positive_1.png)

- **False Negative**
    ![False Negative](results_urgent\gradcam\false_negative_2.png)

- A model's behaviour cannot be judged by just metrics alone and Grad-CAM can easily show it through saliency maps. Saliency maps provide approximate explanations of model behaviour and do not establish causal reasoning, diagnostic correctness or accurate lesion localization.

- To illustrate, a false-positive result occurs when a patient is normal or has drusen but is inaccurately labeled as an urgent referral, and this can cause undue distress or unnecessary investigation for the patient and place extra burdens on the healthcare system. However, a false-negative result is far more serious, because in this instance, a patient with choroidal neovascularization or diabetic macular edema is not appropriately referred, which could result in irreversible visual loss.

- A doctor would still need to examine the original OCT scans, retinal morphology, image quality, patient symptoms, medical history and any additional clinical findings. The referral prediction should support clinical decision-making rather than replace professional judgement.

- Although the dataset uses anonymized or randomized identifiers, medical images should still be treated as potentially sensitive information. Patient identifiers, associated metadata and medical images should be handled securely, with appropriate access restrictions and compliance with applicable data-protection requirements.

## 7 · Use of AI tools (5 %)
ChatGPT:
- To modify the load folder function (classes), to exclude files (`.ipynb_checkpoints` / `__pycache__` ) as they do not contain any image. It was verified by checking the image count, which stayed the same before and after for the respective classes.
- To handle duplicates that existed in both the training and testing data, generated the code that removes the identical images only from the training data, that have a Euclidean distance of ~0.0001. It was verified by comparing the count of images present before and after removing duplicates.
- To perform checks on patient ID distribution between training, validation and testing datasets and also among the classes. It was verified by comparing it with the research paper numbers. 
- To design an efficient way to carry out the augmentation experimenst along with the baseline model and deep learning models. Code was verified by looking at the structure and by checking the results generated for the specific tasks.

## 8 · Conclusion (documentation and communication, 5 %)

The system demonstrates a promising ability to detect urgent cases, with sensitivity of 98.2%, but its specificity of 68.8% highlights a significant opportunity for improvement. The precise causes of the 156 false positives cannot be established from the confusion matrix alone; they require examination of individual predictions, disease-specific errors and corresponding OCT images.

## References
Kermany D, Goldbaum M, Cai W ...
Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning
Cell, 172, 1122-1131.e9

Data Source: https://data.mendeley.com/datasets/rscbjbr9sj/2 

Initial Code Template provided by : Prof. Dr. Judith Cerit (github: @profdrjcerit )

chatgpt.com