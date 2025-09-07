import cv2
import numpy as np

# --- 1. DEFINE CONSTANTS AND LOAD THE MODEL ---

# Define the paths
ONNX_MODEL_PATH = 'C:/Users/itism/Documents/PROJECTS/drone/runs/detect/train/weights/best.onnx'
INPUT_IMAGE_PATH = 'C:/Users/itism/Documents/PROJECTS/drone/jj2.jpg'

# Load the ONNX model using OpenCV's DNN module
net = cv2.dnn.readNetFromONNX(ONNX_MODEL_PATH)

# Define the class names your model was trained on
# Make sure the order is correct!
CLASS_NAMES = ['crack', 'pothole']

# --- 2. PRE-PROCESS THE INPUT IMAGE ---

# Load the input image
image = cv2.imread(INPUT_IMAGE_PATH)
original_height, original_width = image.shape[:2]

# Prepare the image for the model:
# 1. Resize to 640x640 pixels
# 2. Scale pixel values from 0-255 to 0-1
# 3. Transpose dimensions from (H, W, C) to (C, H, W)
[height, width, _] = image.shape
length = max(height, width)
img = np.zeros((length, length, 3), np.uint8)
img[0:height, 0:width] = image
scale = length / 640.0

blob = cv2.dnn.blobFromImage(img, scalefactor=1/255.0, size=(640, 640), swapRB=True)

# --- 3. RUN PREDICTION (FORWARD PASS) ---

# Set the input blob for the network
net.setInput(blob)

# Forward pass through the network to get the raw output
outputs = net.forward()

# --- 4. POST-PROCESS THE RESULTS ---

# The raw output is a matrix of detections. Each row is a detection.
# Columns are: [center_x, center_y, width, height, prob_class_1, prob_class_2, ...]
outputs = np.array([cv2.transpose(outputs[0])])
rows = outputs.shape[1]

boxes = []
scores = []
class_ids = []

# Loop through each detection
for i in range(rows):
    classes_scores = outputs[0][i][4:]
    (minScore, maxScore, minClassLoc, (x, maxClassIndex)) = cv2.minMaxLoc(classes_scores)
    
    # Check if the confidence score is above a threshold
    if maxScore >= 0.25:
        # Get bounding box coordinates
        box = [
            outputs[0][i][0] - (0.5 * outputs[0][i][2]), 
            outputs[0][i][1] - (0.5 * outputs[0][i][3]),
            outputs[0][i][2], 
            outputs[0][i][3]
        ]
        boxes.append(box)
        scores.append(maxScore)
        class_ids.append(maxClassIndex)

# Apply Non-Maximum Suppression to remove overlapping boxes
result_boxes = cv2.dnn.NMSBoxes(boxes, scores, 0.25, 0.45, 0.5)

# --- 5. DRAW THE FINAL DETECTIONS ---

# Loop through the final, filtered boxes
for i in range(len(result_boxes)):
    index = result_boxes[i]
    box = boxes[index]
    
    # Scale the box coordinates back to the original image size
    x = int((box[0]) * scale)
    y = int((box[1]) * scale)
    w = int(box[2] * scale)
    h = int(box[3] * scale)
    
    # Draw the bounding box and label
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    label = f"{CLASS_NAMES[class_ids[index]]}: {scores[index]:.2f}"
    cv2.putText(image, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

# --- 6. DISPLAY THE RESULT ---

cv2.imshow('OpenCV DNN Detection', image)
cv2.waitKey(0)
cv2.destroyAllWindows()