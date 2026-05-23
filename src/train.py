import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Model


# 1. CARGA DEL DATASET
df = pd.read_csv("./data/ham10000/HAM10000_metadata.csv")


# 2. DEFINIR RUTAS DE IMÁGENES
base_paths = [
    "./data/ham10000/HAM10000_images_part_1",
    "./data/ham10000/HAM10000_images_part_2"
]


def find_image(image_id):
    for base in base_paths:
        path = os.path.join(base, f"{image_id}.jpg")
        if os.path.exists(path):
            return path
    return None


df["path"] = df["image_id"].apply(find_image)
df = df.dropna(subset=["path"])


# 3. ENCODING DE ETIQUETAS
le = LabelEncoder()
df["label"] = df["dx"].astype(str)


# 4. SPLIT TRAIN / VAL / TEST
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    stratify=df["label"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    stratify=temp_df["label"],
    random_state=42
)

print("Train:", len(train_df))
print("Val:", len(val_df))
print("Test:", len(test_df))


# 5. IMAGE GENERATORS
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)


train_gen = train_datagen.flow_from_dataframe(
    train_df,
    x_col="path",
    y_col="label",
    target_size=(224, 224),
    class_mode="categorical",
    batch_size=32
)

val_gen = test_datagen.flow_from_dataframe(
    val_df,
    x_col="path",
    y_col="label",
    target_size=(224, 224),
    class_mode="categorical",
    batch_size=32
)

test_gen = test_datagen.flow_from_dataframe(
    test_df,
    x_col="path",
    y_col="label",
    target_size=(224, 224),
    class_mode="categorical",
    batch_size=32,
    shuffle=False
)


# 6. MODELO
base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

x = GlobalAveragePooling2D()(base_model.output)
x = Dropout(0.3)(x)
output = Dense(7, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=output)


# 7. COMPILAR MODELO
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# 8. ENTRENAMIENTO
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=10
)


# 9. EVALUACIÓN FINAL
loss, acc = model.evaluate(test_gen)
print("Test Accuracy:", acc)


# 10. GUARDAR MODELO
os.makedirs("./models", exist_ok=True)
model.save("./models/skin_cancer_model.h5")
print("Modelo guardado correctamente.")