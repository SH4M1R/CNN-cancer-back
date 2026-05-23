# 🧠 CNN Skin Cancer Detection (HAM10000)

Este proyecto implementa una red neuronal convolucional (CNN) para la clasificación de lesiones de piel a partir del dataset HAM10000.

El flujo del proyecto sigue la metodología **CRISP-DM**, incluyendo:
- Comprensión del negocio
- Comprensión de los datos
- Preparación de datos
- Modelado
- Evaluación

---

# 📌 Dataset (IMPORTANTE)

Este proyecto utiliza el dataset:

👉 HAM10000 (Skin Lesion Images)

⚠️ Debido al tamaño del dataset, **no está incluido en este repositorio**.

## 🔽 Descarga manual:

Debes descargarlo desde Kaggle:

https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000

---

## 📁 Estructura esperada del dataset

Después de descargarlo, organízalo así:

data/
└── ham10000/

├── HAM10000_metadata.csv

├── HAM10000_images_part_1/

└── HAM10000_images_part_2/



---

# ⚙️ Instalación del entorno

## 1. Clonar el repositorio

```bash
git clone https://github.com/SH4M1R/CNN-cancer-back.git
cd CNN-cancer-back
```

## 2. Crear entorno virtual

```bash
python -m venv venv
```

## 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

## 4. Ejecutar modelo

Puede llegar a tardar un buen rato xd

```bash
python src/train.py
```

Después del entrenamiento, el modelo se guarda en:

models/skin_cancer_model.h5

