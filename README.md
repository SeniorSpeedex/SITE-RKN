# Semantic Image Similarity Search Website for FSUE "GRCHC"
## Project Demo

Watch the application in action(RUS):

https://github.com/user-attachments/assets/d026ee59-097d-4efc-a875-c4708b681c54
## Project Structure

The project should have the following structure:

```text
/Our Project/
├── app2.py (or app2_updt.py)
├── templates/
│   └── index2.html
└── static/
    ├── images/
    ├── style2.css
    └── logo.png
```

## Technologies Used

1. **Flask** — web application framework.
2. **NumPy** — numerical computations and array operations.
3. **TensorFlow Keras** — deep learning framework.
4. **VGG16** — pre-trained image recognition model included in Keras.
5. **Zipfile, Pandas** — tools for working with files and data.
6. **PIL (Pillow)** — image processing.

All technologies used are open-source.

## Installation

Install the required dependencies:

```bash
pip install tensorflow numpy pandas flask zipfile pillow mimetypes datetime
```

## How to Run

To start the website, run:

```bash
python app2.py
```

Alternatively, you can use the Run button in your IDE.

## Key Features

1. Ability to download images.
2. Search history.
3. Feedback system.

## TODO

1. Extend the system's detection capabilities to include video content.
2. Further train the model on images containing extremist content to enable automatic detection and blocking.
3. Use user feedback to improve and further train the model.

---

**Important:** Before running the application, make sure to add images to the `static/images` folder. These images will be used by the model for comparison.
