# Image Classification Project (DATA 5100-01) - Garbage Classification Using Deep Learning: A Comparative Analysis of Class Imbalance Mitigation Strategies

## Project Overview
This project develops an automated garbage classification system using deep learning to accurately categorize garbage materials into six distinct categories: **paper, glass, plastic, metal, cardboard, and trash**. Using transfer learning with ResNet34 on 2,527 waste images, we compared several ways to handle class imbalance (trash is only 5.4% of the dataset). On a clean validation split, the best setup was oversampling with conservative augmentation (10° rotation, 1.1x zoom, ±20% brightness/contrast). It averaged **90.8% accuracy** over three training runs (range 90.1% to 91.3%) and found 77% of the trash photos. This is a course project on one public dataset, not a system tested in a sorting facility.

> **Correction (December 2026).** An earlier version of this page reported 94.0% accuracy and 100% trash recall. Those numbers were too high. The trash photos were repeated *before* the training/validation split, so copies of the same photo landed on both sides. When we recreated that split, every trash photo in the validation set (101 of 101) also had a copy in the training set. We now split first and repeat trash photos in the training part only. All results below come from that corrected run: [script](code/rerun_clean_split.py), [results per run](reports/clean_split_results.csv).

## Data
### Data sourced from Kaggle:

- **Kaggle Garbage Classification Dataset**: 2,527 waste images organized into six categories for recyclable material classification
  - From Kaggle: [Garbage Classification Data](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification)
  - License: Open source for educational and research purposes

**Dataset Structure:**
```
data/Garbage_classification/
├── paper/       (594 images - 23.5%)
├── glass/       (501 images - 19.8%)
├── plastic/     (482 images - 19.1%)
├── metal/       (410 images - 16.2%)
├── cardboard/   (403 images - 15.9%)
└── trash/       (137 images - 5.4%)
```

**Total:** 2,527 images with significant class imbalance requiring special handling during training.

**Class Imbalance Challenge:**
- Trash class represents only 5.4% of dataset (137 images)
- Paper class (majority) represents 23.5% (594 images)
- Imbalance ratio: 4.3:1 (majority:minority)

**REPRODUCIBILITY NOTE:** 
- We use Git LFS (.gitattributes files) in both the data/ and saved_classification_models/ folders to efficiently store large files on GitHub. The image dataset (2,527 images) and trained model files (4 models, ~83 MB each) are tracked with LFS, ensuring exact dataset and model versions are preserved for reproducible results while keeping repository clones fast. The four saved models come from the original runs, before the correction above. They go with the old charts in the notebook, not with the corrected results on this page.

- **Important:** Since `get_image_files(path)` recursively finds ALL images under the specified path, any images placed inside `data/` risk being included in training. For reproducible workflows, external test images should be stored OUTSIDE the `data/` directory (e.g., in a separate `external_testing/` folder at the project root) to guarantee they are never seen during model training.


## Requirements
This project requires the following Python packages:

- **fastai**: Deep learning library for training image classification models with transfer learning
- **torch (PyTorch)**: Underlying deep learning framework
- **torchvision**: Computer vision datasets and model architectures
- **PIL (Pillow)**: Image processing and manipulation
- **matplotlib**: Visualization and plotting
- **numpy**: Numerical computations

**Environment:**
- Python
- Jupyter Notebook/Lab (Local GPU prefered if permitted) or Google Colab (Remote GPU recommended)
- CUDA (for GPU acceleration)

All dependencies are listed in `requirements.txt`. Run `pip install -r "requirements.txt"` to install libraries.

## Analysis
The complete data preparation, model training, evaluation, and comparative analysis are documented in [image_classification.ipynb](https://github.com/dcnguyen060899/SU_data_5100-01_image_classification/blob/main/code/image_classification.ipynb), located in the code folder. Its charts and training logs are from the original runs and are labeled that way. The corrected comparison is in [rerun_clean_split.py](code/rerun_clean_split.py).

### Our workflow summary:

1. **Baseline Model Training**
   - Implemented transfer learning with ResNet34 using ImageNet pre-trained weights
   - Applied basic data augmentation (resize to 224×224, vertical flipping, normalization)
   - Trained for 1 epoch to establish baseline performance
   - **Result:** 82.4% accuracy, 55% trash recall

2. **Class Imbalance Investigation**
   - Analyzed confusion matrix to identify misclassification patterns between similar classes
   - Identified minority class (trash) underperformance due to limited training samples
   - Designed four experimental approaches to reduce the effect of class imbalance
   - Compared them on overall accuracy, trash recall, and per-class performance

3. **Approach 1: Oversampling + Aggressive Augmentation**
   - Repeated each trash photo 4 times in the training set. The other classes were not repeated, because each is already more than half the size of the largest class
   - Applied aggressive augmentation: 30° rotation, 1.5x zoom, ±40% brightness/contrast
   - Trained for 5 epochs
   - **Result:** 88.6% accuracy, 79% trash recall

4. **Approach 2: Oversampling + Conservative Augmentation** (best accuracy)
   - Same oversampling as Approach 1
   - Applied conservative augmentation: 10° rotation, 1.1x zoom, ±20% brightness/contrast
   - Rationale: we assumed items on a conveyor belt rotate little and the lighting is controlled
   - **Result:** 90.8% accuracy, 77% trash recall

5. **Approach 3: Weighted Cross-Entropy Loss Only**
   - No oversampling
   - Weighted the loss by inverse class frequency (trash weight: 18.4, paper weight: 4.3)
   - Applied aggressive augmentation
   - **Result:** 88.3% accuracy, 83% trash recall (highest of the setups we tried)

6. **Approach 4: Both Oversampling + Weighted Loss Combined**
   - Each trash photo counts about 17 times as much as a paper photo (4 repeats × a weight ratio of 4.3)
   - **Result:** 87.6% accuracy, 82% trash recall

7. **External Image Check**
   - Ran the original conservative model on two photos taken at home: a plastic bottle and a cardboard box
   - It labeled both correctly. Two photos are a demonstration, not evidence that the model works in new settings

8. **Model Comparison and Selection**
   - Scored every approach on the same 505 validation photos, with three training runs each (seeds 0, 1, 2)
   - Added one control in the corrected run: conservative augmentation with no oversampling and no loss weights

## Results
Accuracy is the mean of three training runs, with the lowest and highest run in parentheses. Trash recall is pooled over the three runs (28 trash photos per run, 84 in total).

| Setup | Accuracy | Trash recall | Plastic | Cardboard |
|-------|----------|--------------|---------|-----------|
| **Oversampling + conservative augmentation** | **90.8%** (90.1–91.3) | 77% (65/84) | 90.8% | 92.8% |
| Conservative augmentation only (control) | 89.6% (89.3–89.9) | 73% (61/84) | 90.4% | 92.0% |
| Oversampling + aggressive augmentation | 88.6% (87.5–89.3) | 79% (66/84) | 86.2% | 90.9% |
| Weighted loss + aggressive augmentation | 88.3% (87.9–88.9) | **83%** (70/84) | 87.9% | 89.8% |
| Oversampling + weighted loss + aggressive augmentation | 87.6% (86.1–88.9) | 82% (69/84) | 84.0% | 89.8% |
| Baseline, 1 epoch | 82.4% (81.6–83.0) | 55% (46/84) | 79.1% | 87.5% |

With 505 validation photos, any single accuracy here carries about ±2.5 percentage points of sampling error (95%).

## Main Findings:

1. **Conservative augmentation did better than aggressive augmentation.**
   - With the same oversampling, it was ahead in all three runs, by 2.2 points on average (6 to 18 more photos correct out of 505)

2. **Oversampling the trash class helped a little.**
   - Compared with conservative augmentation alone, it was ahead in all three runs, by 1.2 points on average (4 to 8 photos)

3. **Weighted loss did not fail on trash.**
   - The earlier version said it did (70% recall against 100% for the oversampling approaches). That comparison was unfair, because only the oversampling approaches had seen copies of their validation trash photos
   - On the clean split, weighted loss found the most trash (83%), with lower overall accuracy than the best setup

4. **Combining oversampling and weighted loss brought no clear gain.**
   - It averaged slightly lower accuracy than either method alone, but the differences are about one point and vary between runs

5. **Trash is still the hardest class.**
   - The best setup misses about 1 in 4 trash photos. With 28 trash photos per run, one photo moves recall by 3.6 points, so small differences in trash recall are not meaningful

## Study Limitations
- Data from a single Kaggle dataset, limiting diversity of waste item appearances and backgrounds
- Only six waste categories; real-world facilities may require additional classes (e-waste, organic, hazardous)
- Training data from 2,527 images may not capture all visual variations in real sorting facilities
- Only two outside photos were tried; a real check needs a larger external test set
- Class imbalance mitigation focused on oversampling and weighted loss; other techniques (SMOTE, focal loss) not explored
- There is no separate test set. The best setup was chosen on the same 505 validation photos it is scored on, so its accuracy may be slightly optimistic
- We confirmed that no identical image file appears in both training and validation. We did not check for near-duplicates, such as two photos of the same object
- Three training runs per setup show some of the run-to-run variation, but all use one training/validation split
- No temporal analysis; model performance on images from different time periods or geographic locations unknown

## Recommendation
Among the setups we tried, oversampling with conservative augmentation is the best starting point for overall accuracy. If missing trash is the costly mistake, weighted loss is worth testing further. Neither is ready for use in a facility. The next step would be a larger test set of photos from real sorting conditions.

The [course presentation report](reports/SU_DATA_5100_Presentation_Communication_Report.pdf) was submitted before this correction and still shows the original numbers.

## Author
**Duy Nguyen**
MS in Data Science - Seattle University

Contacts:
- [Email](mailto:dcnguyen060899@gmail.com)
- [LinkedIn](https://www.linkedin.com/in/duwe-ng/)
- [Portfolio](https://duyng-portfolio.com/)

## License
This project is licensed under the [MIT License](LICENSE) - Copyright (c) 2025 Duy Nguyen
