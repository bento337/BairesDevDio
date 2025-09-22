# Transfer Learning - Cats vs Dogs (Colab Notebook)
# Cole este código em um notebook do Colab ou converta para .ipynb se preferir.
# Cada seção corresponde a uma célula no Colab.

# --- CÉLULA 1: Configuração inicial ---
import os
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

print("TensorFlow version:", tf.__version__)
AUTOTUNE = tf.data.AUTOTUNE

# --- CÉLULA 2: Baixar dataset ---
_URL = 'https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip'
path_to_zip = tf.keras.utils.get_file('cats_and_dogs.zip', origin=_URL, extract=True)
base_dir = os.path.join(os.path.dirname(path_to_zip), 'cats_and_dogs_filtered')
train_dir = os.path.join(base_dir, 'train')
val_dir   = os.path.join(base_dir, 'validation')

# --- CÉLULA 3: Criar datasets ---
IMG_SIZE = 224
BATCH_SIZE = 32
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    train_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, label_mode='binary', shuffle=True)
val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    val_dir, image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH_SIZE, label_mode='binary', shuffle=False)
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds   = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- CÉLULA 4: Data augmentation ---
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
], name='data_augmentation')

# --- CÉLULA 5: Modelo Transfer Learning ---
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
base_model = MobileNetV2(input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights='imagenet')
base_model.trainable = False
inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)
x = preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)
model = keras.Model(inputs, outputs)
model.summary()

# --- CÉLULA 6: Compilar e treinar cabeça ---
initial_lr = 1e-3
model.compile(optimizer=keras.optimizers.Adam(learning_rate=initial_lr),
              loss='binary_crossentropy', metrics=['accuracy'])
callbacks = [
    keras.callbacks.ModelCheckpoint('best_model.h5', save_best_only=True, monitor='val_accuracy'),
    keras.callbacks.EarlyStopping(patience=5, monitor='val_loss', restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=2, monitor='val_loss')
]
initial_epochs = 5
history = model.fit(train_ds, epochs=initial_epochs, validation_data=val_ds, callbacks=callbacks)

# --- CÉLULA 7: Plotar histórico ---
def plot_history(h):
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12,4))
    plt.subplot(1,2,1)
    plt.plot(h.history['loss'], label='train_loss')
    plt.plot(h.history['val_loss'], label='val_loss')
    plt.legend(); plt.title('Loss')
    plt.subplot(1,2,2)
    plt.plot(h.history['accuracy'], label='train_acc')
    plt.plot(h.history['val_accuracy'], label='val_acc')
    plt.legend(); plt.title('Accuracy')
    plt.show()
plot_history(history)

# --- CÉLULA 8: Fine-tuning ---
base_model.trainable = True
fine_tune_at = len(base_model.layers) - 30
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False
model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-5),
              loss='binary_crossentropy', metrics=['accuracy'])
fine_epochs = 10
total_epochs = initial_epochs + fine_epochs
history_fine = model.fit(train_ds, epochs=total_epochs, initial_epoch=history.epoch[-1],
                         validation_data=val_ds, callbacks=callbacks)

# --- CÉLULA 9: Avaliar e salvar ---
loss, acc = model.evaluate(val_ds)
print("Val loss:", loss, "Val accuracy:", acc)
model.save('cats_vs_dogs_saved_model')

# --- CÉLULA 10: Matriz de confusão ---
from sklearn.metrics import confusion_matrix, classification_report
y_true = np.concatenate([y for x,y in val_ds], axis=0)
y_pred_prob = model.predict(val_ds)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()
print(classification_report(y_true, y_pred, target_names=['cat','dog']))
print(confusion_matrix(y_true, y_pred))
