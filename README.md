# 🧠 Alzheimer’s Disease Detection Using Deep Learning

A web-based **Alzheimer’s Disease Detection System** that analyzes brain MRI images and predicts the dementia stage using a trained TensorFlow deep learning model. The application provides a simple Flask-based web interface where users can upload an MRI image and receive a predicted classification.

## 🚀 Features

* 🧠 Brain MRI image classification
* 🤖 TensorFlow-based deep learning model
* 🔄 Transfer learning using an Inception-based architecture
* 🌐 Flask web application
* 📤 MRI image upload and prediction
* 📊 Four-stage classification
* 📋 Displays information about the predicted stage
* 💾 Pre-trained TensorFlow graph included

## 🔬 Classification Categories

The trained model classifies MRI images into four categories:

1. **Non-Demented**
2. **Very Mild Demented**
3. **Mild Demented**
4. **Moderate Demented**

These four labels are defined in the project's trained label file.

## 🛠️ Technologies Used

* **Python**
* **Flask**
* **TensorFlow**
* **NumPy**
* **HTML/CSS**
* **JavaScript**
* **Inception-based Transfer Learning**
* **TensorFlow Frozen Graph (.pb)**

## The application uses Flask to handle the web interface and MRI upload, while the uploaded image is passed to the TensorFlow prediction model.

# 📂 Project Structure

```text
Alzheimer-Disease-Detection/
│
├── app.py
├── label_image.py
├── retrain.py
├── retrained_graph.pb
├── retrained_labels.txt
│
├── templates/
│   ├── index.html
│   ├── index1.html
│   ├── about.html
│   ├── model.html
│   ├── login.html
│   └── chart.html
│
├── static/
│   ├── css/
│   ├── js/
│   └── images/
│
└── README.md
```

> Make sure the `templates` and `static` folders are present if you are using the original web interface.

---

# 💻 Requirements

Recommended environment for running this project on Windows:

* Windows 10/11
* Python 3.10
* pip
* Flask
* NumPy
* TensorFlow 2.10.1

The prediction code uses `tensorflow.compat.v1`, so using a compatible TensorFlow version is recommended.

---

# 📥 Installation Guide

## 1. Install Python

Download and install **Python 3.10**.

During installation, make sure to select:

```text
☑ Add Python to PATH
```

After installation, open Command Prompt and verify:

```cmd
python --version
```

or:

```cmd
py --version
```

You should see something similar to:

```text
Python 3.10.x
```

Check pip:

```cmd
pip --version
```

---

# 📁 2. Download the Project

Clone the repository:

```cmd
git clone https://github.com/YOUR-USERNAME/Alzheimer-Disease-Detection.git
```

Move into the project folder:

```cmd
cd Alzheimer-Disease-Detection
```

If you downloaded the project as a ZIP file, extract it first and open Command Prompt inside the extracted project folder.

For example:

```text
C:\Users\YourName\Desktop\Alzheimer-Disease-Detection
```

Then:

```cmd
cd "C:\Users\YourName\Desktop\Alzheimer-Disease-Detection"
```

---

# 🐍 3. Create a Virtual Environment

It is recommended to create a separate Python environment for this project.

Run:

```cmd
python -m venv venv
```

Activate it:

```cmd
venv\Scripts\activate
```

After activation, your Command Prompt should look similar to:

```text
(venv) C:\Users\YourName\Desktop\Alzheimer-Disease-Detection>
```

---

# 📦 4. Install Required Libraries

Upgrade pip:

```cmd
python -m pip install --upgrade pip
```

Install the required packages:

```cmd
pip install Flask numpy tensorflow==2.10.1
```

You can verify TensorFlow:

```cmd
python -c "import tensorflow as tf; print(tf.__version__)"
```

Expected:

```text
2.10.1
```

---

# 🧠 5. Check the Trained Model

The following two files are required for prediction:

```text
retrained_graph.pb
retrained_labels.txt
```

They should be located in the **same directory as `app.py` and `label_image.py`**:

```text
Alzheimer-Disease-Detection/
│
├── app.py
├── label_image.py
├── retrained_graph.pb
└── retrained_labels.txt
```

The prediction script loads these files directly:

```python
model_file = "retrained_graph.pb"
label_file = "retrained_labels.txt"
```

---

# ▶️ 6. Run the Project

Make sure you are inside the project directory and the virtual environment is activated.

Run:

```cmd
python app.py
```

You should see Flask start the development server.

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

or:

```text
http://localhost:5000/
```

---

# 🖼️ 7. Make a Prediction

1. Open the web application.
2. Navigate to the prediction/model page.
3. Upload a brain MRI image.
4. Submit the image.
5. The Flask application sends the uploaded image to the TensorFlow model.
6. The model predicts one of the four classes.
7. The application displays information about the predicted stage.

The `/predict` route receives the uploaded image, temporarily saves it, sends it to the prediction function, and removes the uploaded file afterward.

---

# 🔍 How the Model Works

The project uses a **transfer-learning approach**.

The training process uses a pre-trained image recognition architecture and retrains the final classification layer for the project's own image classes. The supplied training script supports Inception V3 and MobileNet architectures.

The trained model processes an input image by:

```text
MRI Image
     ↓
Image Preprocessing
     ↓
Resize to 299 × 299
     ↓
TensorFlow Model
     ↓
Feature Extraction
     ↓
Softmax Classification
     ↓
Predicted Alzheimer’s Category
```

The prediction code resizes images to **299 × 299** and normalizes them before running the TensorFlow graph.

---

# 🏋️ Model Training / Retraining

The project also contains `retrain.py`, which is based on TensorFlow's transfer-learning retraining approach.

The training dataset should be organized using one folder for each class:

```text
dataset/
│
├── mild demented/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
│
├── moderate demented/
│   ├── image1.jpg
│   └── ...
│
├── non demented/
│   ├── image1.jpg
│   └── ...
│
└── verymild demented/
    ├── image1.jpg
    └── ...
```

The folder names are used as the image labels during training.

The training script separates the images into:

* Training data
* Testing data
* Validation data

and creates a trained TensorFlow graph and label file.

> **Note:** If you only want to run the existing application, you do **not** need to retrain the model. The supplied `retrained_graph.pb` and `retrained_labels.txt` are used for prediction.

---

# 📊 Model Evaluation

During training, the script calculates:

* Training accuracy
* Validation accuracy
* Test accuracy
* Cross-entropy loss

It also supports TensorBoard summaries for monitoring the training process.

---

# 🧩 Prediction Pipeline

The prediction pipeline is implemented in `label_image.py`.

```text
Uploaded MRI
     ↓
Image Loading
     ↓
299 × 299 Resize
     ↓
Normalization
     ↓
Load retrained_graph.pb
     ↓
TensorFlow Inference
     ↓
Load retrained_labels.txt
     ↓
Predicted Class
```

The model output is processed using the trained label file, and the predicted label is returned to the Flask application.

---

# 🐛 Troubleshooting

## Python is not recognized

If you see:

```text
'python' is not recognized as an internal or external command
```

install Python again and enable:

```text
Add Python to PATH
```

You can also try:

```cmd
py --version
```

---

## TensorFlow installation problem

First check your Python version:

```cmd
python --version
```

For this project, use the recommended Python 3.10 environment.

Then try:

```cmd
pip uninstall tensorflow
pip install tensorflow==2.10.1
```

---

## Model file not found

If you get an error similar to:

```text
FileNotFoundError
```

check that these files are in the same directory as `app.py`:

```text
retrained_graph.pb
retrained_labels.txt
```

---

## Flask application does not start

Make sure the virtual environment is activated:

```cmd
venv\Scripts\activate
```

Then run:

```cmd
python app.py
```

---

# ⚠️ Disclaimer

This project is intended for **educational and research purposes only**. It is a machine-learning-based image classification project and should **not be used as a medical diagnostic tool**. Medical diagnosis should always be performed by qualified healthcare professionals using appropriate clinical evaluation and diagnostic procedures.

---

# 👨‍💻 Author

**Sayan Mandal**

B.Tech – Computer Science & Engineering

---

# ⭐ If You Like This Project

If you find this project useful for learning about **Deep Learning, TensorFlow, Medical Image Classification, or Flask**, consider giving the repository a ⭐ on GitHub.
