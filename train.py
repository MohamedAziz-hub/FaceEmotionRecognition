import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
import cv2
from sklearn.preprocessing import LabelEncoder


def load_data(data_dir):
    """Charge toutes les images disponibles"""
    images = []
    labels = []

    print("📁 Chargement des images...")

    for emotion in os.listdir(data_dir):
        emotion_path = os.path.join(data_dir, emotion)
        if os.path.isdir(emotion_path):
            # Prendre toutes les images disponibles
            image_files = [f for f in os.listdir(emotion_path)
                           if f.endswith(('.jpg', '.png', '.jpeg'))]

            print(f"  {emotion}: {len(image_files)} images")

            for img_file in image_files:
                img_path = os.path.join(emotion_path, img_file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

                if img is not None:
                    img = cv2.resize(img, (48, 48))
                    img = img / 255.0
                    images.append(img)
                    labels.append(emotion)

    # Conversion
    images = np.array(images).reshape(-1, 48, 48, 1)
    labels = np.array(labels)

    # Encoder les labels
    le = LabelEncoder()
    labels = le.fit_transform(labels)

    return images, labels, le.classes_


def train_model():
    # Charger toutes les données
    print("🚀 DÉBUT DE L'ENTRAÎNEMENT")

    X_train, y_train, classes = load_data('dataset/train')
    X_test, y_test, _ = load_data('dataset/test')

    print(f"\n🎭 Classes détectées: {classes}")
    print(f"📊 Images d'entraînement: {len(X_train)}")
    print(f"📊 Images de test: {len(X_test)}")

    # Modèle CNN
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(48, 48, 1)),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.25),

        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(2, 2),
        layers.Dropout(0.35),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(len(classes), activation='softmax')
    ])

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\n🧠 Architecture du modèle:")
    model.summary()

    # Data augmentation
    datagen = tf.keras.preprocessing.image.ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True,
        zoom_range=0.1
    )

    # Entraînement
    print("\n🎯 Entraînement en cours...")

    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=32),
        steps_per_epoch=len(X_train) // 32,
        epochs=30,
        validation_data=(X_test, y_test),
        verbose=1
    )

    # Sauvegarde
    os.makedirs('models', exist_ok=True)
    model.save('models/emotion_model.h5')
    print("💾 Modèle sauvegardé: models/emotion_model.h5")

    # Évaluation finale
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n✅ Accuracy finale: {test_acc:.4f}")

    return model


if __name__ == "__main__":
    train_model()