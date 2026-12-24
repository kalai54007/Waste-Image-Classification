# Waste Image Classification with a CNN

This project trains a convolutional neural network from scratch to classify a photo of a waste item as **cardboard, glass, metal, paper, plastic, or trash**. The model assigns one label to the whole image.

## Run in Google Colab

1. Open the project notebook in [Google Colab](https://colab.research.google.com/).
2. Choose **Runtime → Run all**. The notebook downloads [TrashNet](https://github.com/garythung/trashnet), extracts the images under `/content/`, and displays a sample from each class.
3. Review the training curves, test scores, and confusion matrix. The final cell reloads the model and compares a prediction with the actual label of a test image.
4. Download `waste_classification.keras` from the Colab Files panel before the runtime resets to keep the trained model.

The notebook uses Python, TensorFlow/Keras, NumPy, scikit-learn, Matplotlib, and Pillow.

## Repository contents

- `Notebook/Waste_Image_Classification.ipynb` — notebook for downloading the dataset, training, and evaluating the CNN.
- `model/waste_classification.keras` — saved trained model, ready for inference.

## Dataset and preprocessing

TrashNet contains 2,527 labelled images. The notebook assigns integer labels in alphabetical order.

| Label | Category | Images |
|---:|---|---:|
| 0 | Cardboard | 403 |
| 1 | Glass | 501 |
| 2 | Metal | 410 |
| 3 | Paper | 594 |
| 4 | Plastic | 482 |
| 5 | Trash | 137 |

The notebook resizes each RGB image to 128 × 128 pixels and divides pixel values by 255 to scale them to the range 0–1. A stratified split keeps class proportions similar across the training (70%), validation (15%), and test (15%) sets.

During training, Keras randomly flips images horizontally, rotates them by up to 36°, and varies the zoom by up to 10%. These transformations are disabled during validation and inference.

## CNN architecture

Each convolution uses a 3 × 3 kernel and ReLU activation. A 2 × 2 max pooling layer then reduces the spatial dimensions while retaining the strongest response in each window.

| Stage | Operation | Output per image |
|---|---|---|
| Input | Normalized RGB image | 128 × 128 × 3 |
| Block 1 | 32 filters and max pooling | 63 × 63 × 32 |
| Block 2 | 64 filters and max pooling | 30 × 30 × 64 |
| Block 3 | 128 filters and max pooling | 14 × 14 × 128 |
| Flatten | Convert feature maps to a vector | 25,088 |
| Dense | 128 ReLU units and 50% dropout | 128 |
| Output | Softmax | 6 probabilities |

The model trains for **25 epochs** with a batch size of **32**. Adam updates the weights using sparse categorical cross-entropy, which accepts the integer labels directly.

## Evaluation

The notebook plots training and validation accuracy and loss after training. If training loss keeps falling while validation loss rises over several epochs, the model may be overfitting.

The held-out test set provides three measures of performance.

| Metric | What it shows |
|---|---|
| Accuracy | The fraction of test images classified correctly |
| Macro F1-score | The mean of the six class F1-scores, giving trash the same weight as the more frequent paper class |
| Confusion matrix | Which materials the model confuses, with actual classes in rows and predictions in columns |

## Predict a new image

Place a photo named `sample.jpg` in the working directory. The example loads the model included in `model/`. The saved model expects normalized pixels, so the example repeats the training preprocessing and preserves the original label order.

```python
import numpy as np
from tensorflow import keras

classes = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
model = keras.models.load_model("model/waste_classification.keras", compile=False)

image = keras.utils.load_img("sample.jpg", target_size=(128, 128))
pixels = keras.utils.img_to_array(image) / 255.0
probabilities = model.predict(pixels[None, ...], verbose=0)[0]
print(classes[np.argmax(probabilities)])
```

The model always selects one of the six categories, even when the photo contains multiple objects or an unfamiliar material.
