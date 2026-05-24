# Campus Signage Object Detection Using YOLOv8

Deep Learning project for detecting and classifying indoor campus signs using transfer learning and fine-tuning with YOLOv8.

## Classes
- `directional_sign`
- `facility_sign`
- `room_number_sign`

## Project Structure
```
├── DL_Project_Part1_Faryal_Bahawiii.ipynb   # Main notebook
├── DL_Project_Part1_Report_Faryal_Bahawi.pdf  # Project report
├── requirements.txt
└── README.md
```

## Dataset
The dataset contains ~100 annotated images in YOLOv8 format, split 80/10/10 (train/val/test).
Annotations were created using Roboflow.

Dataset link: https://drive.google.com/drive/folders/1kt4f7RIDzd5iodQT2_e1ddt3Ahkb1NEL

> Images are not included in this repository.

## How to Run

1. Clone the repo:
```bash
git clone https://github.com/Faryal-Bahawi/your-repo-name.git
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Open the notebook in Google Colab or Jupyter and follow the steps.
   - Mount your Google Drive and point the dataset path to your own copy of the dataset.

## Results

| Stage | mAP50 | mAP50-95 |
|---|---|---|
| Baseline (no training) | 0.001 | 0.0001 |
| Hyperparameter tuning (best run, 2 epochs) | 0.401 | 0.268 |
| Fine-tuned model (50 epochs, frozen backbone) | 0.689 | 0.634 |
| Cosine Annealing LR (innovation) | 0.720 | 0.541 |

## Techniques Used
- Transfer learning from COCO-pretrained YOLOv8n
- Random search hyperparameter tuning
- Backbone layer freezing (freeze=10)
- Data augmentation (Mosaic, HSV, flipping, scaling)
- Cosine Annealing LR scheduling with warm-up (cos_lr=True, warmup_epochs=3)

## References
- Ultralytics YOLOv8: https://github.com/ultralytics/ultralytics
- Loshchilov & Hutter, "SGDR: Stochastic Gradient Descent with Warm Restarts", ICLR 2017
