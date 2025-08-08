import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

model = tf.keras.models.load_model("model/waste_cnn_model.h5")

img_path = "predict/test_image.jpg"

img = image.load_img(img_path, target_size=(150,150))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

prediction = model.predict(img_array)
classes = ['cardboard', 'glass', 'metal', 'paper', 'plastique', 'trash']
print(f" Prédiction : {classes[np.argmax(prediction)]}")
