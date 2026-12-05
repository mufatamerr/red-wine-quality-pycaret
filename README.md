# Red Wine Quality Classification with PyCaret

**Author:** Mustafa Tamer
**Course:** AI – Final Research Project (Project 0), Sheridan College

**Video presentation:** https://www.loom.com/share/aef38699dcdb459db58e09591ac5fe1b)

## Abstract

This project predicts the sensory quality score of Portuguese red Vinho Verde wines from 11 physicochemical measurements, using the UCI Wine Quality red wine dataset (1,599 samples, quality scores 3–8). The task was treated as six-class classification and built in PyCaret following the official classification workflow: exploratory analysis, setup with a stratified 70/30 train/hold-out split, 5-fold cross-validation and z-score normalization, automated comparison of about 15 classifiers, hyperparameter tuning, evaluation, and finalization of the model. A Random Forest classifier performed best, at about 0.65 mean cross-validated accuracy, and random-search tuning did not improve on its default settings. On the 30% hold-out set it reached 0.67 accuracy, 0.85 AUC, 0.65 weighted F1 and 0.46 Cohen's kappa, well above the 0.43 accuracy of always predicting the most common score. Alcohol, sulphates and volatile acidity were the most influential features. The main limitation is class imbalance: scores 5 and 6 are predicted well, but the rare scores 3, 4 and 8 are mostly misclassified.

## Results (30% hold-out set)

| Model | Accuracy | AUC | Weighted F1 | Kappa | MCC |
|---|---|---|---|---|---|
| Random Forest | 0.671 | 0.850 | 0.648 | 0.463 | 0.466 |

## Dataset

Wine Quality Data Set (red wine) from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/186/wine+quality

P. Cortez, A. Cerdeira, F. Almeida, T. Matos and J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 47(4):547–553, 2009.

The notebook downloads the data automatically.

## How to run

PyCaret 3.3.2 only supports **Python 3.9–3.11**, so it will not install on current Google Colab. Run it locally:

```bash
conda create -y -n pycaret311 python=3.11
conda activate pycaret311
pip install pycaret shap jupyter
jupyter notebook
```

On macOS, LightGBM also needs OpenMP: `brew install libomp`.

Open `Final_Project_0_Red_Wine_Classification.ipynb` and choose **Kernel → Restart Kernel and Run All Cells**. A full run takes about 5 minutes.

## License

Released under the MIT License. See [LICENSE](LICENSE).
