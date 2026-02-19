# Aerial Object Classification

This project is a deep learning-based aerial object classification system that can distinguish between birds and drones in images. It includes a Streamlit web application for easy-to-use real-time classification.

## Features

-   **Two Models:**
    -   A custom-built Convolutional Neural Network (CNN).
    -   A transfer learning model using MobileNetV2.
-   **Web Application:** A user-friendly interface built with Streamlit to upload an image and get a classification result.
-   **Data Augmentation:** The training data is augmented to improve model robustness.
-   **Evaluation:** The models are evaluated using a classification report and confusion matrix.

## Project Structure

```
├── app.py                  # The Streamlit web application
├── data_loader.py          # Loads and preprocesses the data
├── evaluate_cnn.py         # Evaluates the trained model
├── model_cnn.py            # The custom CNN model
├── model_transfer.py       # The transfer learning model
├── requirements.txt        # The project dependencies
├── classification-datasets/  # The image dataset
│   ├── train/
│   ├── test/
│   └── valid/
└── ...
```

## How to Use

1.  **Clone the repository:**
    ```bash
    git clone <repository-url>
    ```
2.  **Install the dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
3.  **Run the Streamlit application:**
    ```bash
    streamlit run app.py
    ```
4.  Open your browser and go to the local URL provided by Streamlit.
5.  Upload an image of a bird or a drone to get the classification.

## Models

### 1. Custom CNN

The `model_cnn.py` file defines a simple CNN from scratch. It's a good baseline to understand the fundamentals of CNNs.

### 2. Transfer Learning with MobileNetV2

The `model_transfer.py` file implements a more advanced model using transfer learning with the pre-trained MobileNetV2 model. This model is more accurate and is the one used in the Streamlit application.

## Training and Evaluation

-   To train the models, you can run `model_cnn.py` or `model_transfer.py`.
-   To evaluate the models, you can run `evaluate_cnn.py`. Make sure to have the correct model file (`cnn_model.h5` or `transfer_model.h5`) in the root directory.
