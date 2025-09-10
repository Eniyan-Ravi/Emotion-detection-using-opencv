

from fer import FER
import matplotlib.pyplot as plt
import cv2
import os


uploaded_dir = 'uploaded_images'
if not os.path.exists(uploaded_dir):
    os.makedirs(uploaded_dir)

#  place your images in the 'uploaded_images' folder or modify this path
image_dir = uploaded_dir

print("Please make sure your images are in the 'uploaded_images' directory.")

# Step 4: Initialize FER Detector

# Initialize the FER detector with MTCNN for better face detection
detector = FER(mtcnn=True)

# Step 5: Define Helper Functions

def map_emotions(emotions_dict):

    mapped_emotions = {}
    for emotion, score in emotions_dict.items():
        if emotion == 'surprise':
            mapped_emotions['excitement'] = score
        else:
            mapped_emotions[emotion] = score
    return mapped_emotions

def annotate_image(image_path, analysis, save_dir='annotated_images'):

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Read the image using OpenCV
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    for face in analysis:
        (x, y, w, h) = face["box"]
        emotions = face["emotions"]
        # Map emotions to include 'excitement'
        mapped_emotions = map_emotions(emotions)
        dominant_emotion = max(mapped_emotions, key=mapped_emotions.get)
        confidence = mapped_emotions[dominant_emotion]
        
        # Draw rectangle around face
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Put emotion text above rectangle
        cv2.putText(img, f"{dominant_emotion.capitalize()} ({confidence*100:.1f}%)", 
                    (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.9, (36,255,12), 2)
    
    # Save the annotated image
    save_path = os.path.join(save_dir, os.path.basename(image_path))
    plt.imsave(save_path, img)
    
    return img

# Step 6: Perform Emotion Detection and Annotate Images

# Supported image formats
supported_formats = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')

# Directory to save annotated images
annotated_dir = 'annotated_images'
if not os.path.exists(annotated_dir):
    os.makedirs(annotated_dir)

# List of desired emotions
desired_emotions = ['angry', 'fear', 'happy', 'sad', 'disgust', 'excitement']

# Iterate over each image and perform emotion detection
for filename in os.listdir(image_dir):
    if filename.lower().endswith(supported_formats):
        image_path = os.path.join(image_dir, filename)
        print(f"\nProcessing {filename}...")
        
        # Read image using OpenCV
        img = cv2.imread(image_path)
        
        if img is None:
            print(f"Error reading {filename}. Skipping.")
            continue
        
        # Detect emotions in the image
        analysis = detector.detect_emotions(img)
        
        if analysis:
            print(f"Emotions detected in {filename}:")
            for idx, face in enumerate(analysis):
                emotions = face["emotions"]
                # Map emotions to include 'excitement'
                mapped_emotions = map_emotions(emotions)
                # Filter to desired emotions only
                filtered_emotions = {k: v for k, v in mapped_emotions.items() if k in desired_emotions}
                if not filtered_emotions:
                    print(f"  Face {idx+1}: No desired emotions detected.")
                    continue
                dominant_emotion = max(filtered_emotions, key=filtered_emotions.get)
                print(f"  Face {idx+1}: {dominant_emotion.capitalize()} ({filtered_emotions[dominant_emotion]*100:.1f}%)")
            
            # Annotate and display the image
            annotated_img = annotate_image(image_path, analysis, annotated_dir)
            
            plt.figure(figsize=(8,6))
            plt.imshow(annotated_img)
            plt.axis('off')
            plt.title(f"Annotated {filename}")
            plt.show()
        else:
            print(f"No faces/emotions detected in {filename}.")

# Step 7: Save the Annotated Images to Your Computer

# If you want to save the images manually, check the 'annotated_images' directory
print("\nAnnotated images have been saved in the 'annotated_images' directory.")
print("You can open the images from this directory using any image viewer.")
