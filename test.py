import cv2
import numpy as np
import tensorflow as tf
import os

print("🎭 DÉTECTION D'ÉMOTIONS EN TEMPS RÉEL")

# Charger le modèle
model_path = 'models/emotion_model.h5'
if not os.path.exists(model_path):
    print("❌ Modèle non trouvé. Lancez d'abord: python train.py")
    exit()

model = tf.keras.models.load_model(model_path)
print("✅ Modèle chargé!")


def get_emotions_from_model():
    """Détecte automatiquement les émotions depuis le modèle"""
    # Créer une image test pour voir les classes
    test_input = np.random.random((1, 48, 48, 1))
    predictions = model.predict(test_input, verbose=0)
    num_classes = predictions.shape[1]

    # Les émotions standard (sans disgust)
    all_emotions = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

    if num_classes == 6:
        # Si le modèle a 6 classes, disgust a été enlevé
        emotions = [emotion for emotion in all_emotions if emotion != 'disgust']
        print("🎭 6 émotions détectées (sans disgust)")
    else:
        # Sinon utiliser toutes les émotions
        emotions = all_emotions
        print("🎭 7 émotions détectées")

    print(f"📋 Émotions: {emotions}")
    return emotions


# Détecter les émotions automatiquement
EMOTIONS = get_emotions_from_model()


def test_webcam():
    """Test avec la webcam"""
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("❌ Webcam non disponible")
        return

    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    print("📹 Détection démarrée - Appuyez sur 'Q' pour quitter")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Redimensionner
        frame = cv2.resize(frame, (800, 600))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détection des visages
        faces = face_cascade.detectMultiScale(gray, 1.1, 4, minSize=(100, 100))

        for (x, y, w, h) in faces:
            try:
                # Prétraiter le visage
                face_roi = gray[y:y + h, x:x + w]
                face_roi = cv2.resize(face_roi, (48, 48))
                face_roi = face_roi / 255.0
                face_roi = face_roi.reshape(1, 48, 48, 1)

                # Prédiction
                predictions = model.predict(face_roi, verbose=0)[0]
                emotion_idx = np.argmax(predictions)
                confidence = predictions[emotion_idx]
                emotion = EMOTIONS[emotion_idx]

                # Couleur selon l'émotion
                colors = {
                    'angry': (0, 0, 255),  # Rouge
                    'disgust': (0, 165, 255),  # Orange
                    'fear': (128, 0, 128),  # Violet
                    'happy': (0, 255, 0),  # Vert
                    'neutral': (255, 255, 0),  # Cyan
                    'sad': (255, 0, 0),  # Bleu
                    'surprise': (0, 255, 255)  # Jaune
                }
                color = colors.get(emotion, (255, 255, 255))

                # Afficher
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = f"{emotion} ({confidence:.2f})"
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            except Exception as e:
                continue

        cv2.imshow('Détection d\'Émotions - Q pour quitter', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Détection terminée")


if __name__ == "__main__":
    test_webcam()