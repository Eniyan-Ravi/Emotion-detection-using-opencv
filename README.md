Here's a detailed README for your code, structured to be clear and informative for a GitHub repository.

-----

#  Facial Emotion Recognition (FER)

This Python script performs facial emotion recognition on a collection of images. It uses the `fer` library, which is built on top of `OpenCV`, to detect faces and analyze the emotions expressed. The script automatically processes images in a designated folder, annotates them with the detected emotions, and saves the results.

-----

##  Features

  - **Automated Processing**: Automatically scans a directory for images and processes them.
  - **Emotion Detection**: Identifies emotions such as **anger, disgust, fear, happiness, sadness**, and **surprise**.
  - **Emotion Mapping**: The script maps the 'surprise' emotion to 'excitement' to better represent a positive, high-arousal state.
  - **Visual Annotation**: Draws bounding boxes around detected faces and labels them with the dominant emotion and its confidence score.
  - **Output Management**: Creates dedicated directories for both input and output images, keeping your project organized.

-----

##  Getting Started

### Prerequisites

Before you run the script, you'll need to install the required Python libraries.

```bash
pip install fer opencv-python matplotlib
```

### Usage

1.  **Clone the Repository**:

    ```bash
    git clone <your-repository-url>
    cd <your-repository-name>
    ```

2.  **Add Your Images**: Place the images you want to analyze into the `uploaded_images` directory. If the directory doesn't exist, the script will create it for you.

3.  **Run the Script**:
    Execute the Python script from your terminal.

    ```bash
    python <your-script-name>.py
    ```

    The script will process each image, print the detected emotions to the console, and display the annotated images. It will then save the annotated images to the newly created `annotated_images` directory.

-----

##  Code Overview

  - **`FER(mtcnn=True)`**: Initializes the emotion detector. Using `mtcnn=True` enables the use of the **Multi-task Cascaded Convolutional Networks (MTCNN)**, which provides more accurate face detection, especially for faces at different scales or orientations.
  - **`map_emotions(emotions_dict)`**: A helper function that takes the emotion scores from the `fer` detector and maps the `surprise` emotion to `excitement`. This is a custom step to align the detected emotions with a more specific set of desired emotional states.
  - **`annotate_image(image_path, analysis, save_dir)`**: This function handles the visual annotation. It uses `OpenCV` to draw a green rectangle around each detected face and places a text label above it showing the dominant emotion and its confidence score. The annotated image is then saved to the `annotated_images` directory.
  - **Main Loop**: The script iterates through all image files in the `uploaded_images` folder. For each image, it performs emotion detection, filters the results to a predefined list of desired emotions, and then calls the `annotate_image` function to create the final output. The annotated images are also displayed using `matplotlib`.

-----

##  Customization

You can easily modify the script to fit your needs:

  - **Change Emotion Mapping**: Edit the `map_emotions` function to change how emotions are categorized. For example, you could map both 'sad' and 'fear' to a more general 'negative' category.
  - **Modify Desired Emotions**: The `desired_emotions` list can be changed to focus on a specific subset of emotions you are interested in.
  - **Adjust Annotation Style**: The `annotate_image` function's `cv2.rectangle` and `cv2.putText` calls can be modified to change the color, font, or size of the annotations.
