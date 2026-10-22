# Campus Signage Detection with YOLOv8

A model that spots and classifies the signs inside campus buildings: directional signs, facility signs and room-number signs. I wanted to see how far a small, hand-built dataset could go with transfer learning, so I took the photos myself, labeled them, and tracked how much each training choice actually helped.

*Deep learning course project, University of New Haven, Spring 2026*

## The data

About 100 photos of indoor signs around campus, annotated in Roboflow in YOLO format and split 80/10/10 into training, validation and test sets. The images aren't stored in this repository, but they're available [on Google Drive](https://drive.google.com/drive/folders/1kt4f7RIDzd5iodQT2_e1ddt3Ahkb1NEL).

## How the model improved

| Stage | mAP50 | mAP50-95 |
|---|---|---|
| Pretrained model, no training | 0.001 | 0.0001 |
| Best run from a random hyperparameter search | 0.401 | 0.268 |
| Fine-tuned for 50 epochs with a frozen backbone | 0.689 | 0.634 |
| Cosine-annealing learning rate with warm-up | 0.720 | 0.541 |

Starting from a COCO-pretrained YOLOv8n, I first ran a random search to find reasonable settings, then fine-tuned with the first 10 backbone layers frozen, so the model kept what it already knew about shapes and edges. Mosaic, color and flip augmentations helped with such a small dataset. I also tried MixUp and CutMix, but measured that they didn't help here and left them out.

The cosine-annealing schedule pushed mAP50 up to 0.720, but mAP50-95 dropped. The model got better at finding signs but slightly less precise about drawing tight boxes around them. That's a trade-off I'd want to understand better with more data.

## What's in this repository

| File | What it is |
|---|---|
| `DL_Project_Part1_Faryal_Bahawiii.ipynb` | The full notebook, from data loading to evaluation |
| `DL_Project_Report_Part1_Faryal_Bahawi.pdf` | The project report |
| `requirements.txt` | Python dependencies |

## Running it yourself

```bash
git clone https://github.com/Faryal-Bahawi/Campus-Sign-Detection-yolov8.git
cd Campus-Sign-Detection-yolov8
pip install -r requirements.txt
```

Then open the notebook in Google Colab or Jupyter, point the dataset path to your copy of the images, and run the cells in order.

## Built with

Python, Ultralytics YOLOv8, PyTorch, Roboflow and Google Colab.

---

Made by **Faryal Bahawi**. More of my work is on my [portfolio](https://faryal-bahawi.netlify.app), and I'm on [LinkedIn](https://www.linkedin.com/in/faryal-bahawi-28027b205/).
