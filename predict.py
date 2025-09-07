from ultralytics import YOLO

# Load your custom-trained model
# The path will be something like 'runs/detect/train/weights/best.pt'
model = YOLO('C:/Users/itism/Documents/PROJECTS/drone/runs/detect/train/weights/best.pt')

# Run prediction on your image
# The 'save=True' argument will automatically save the result with boxes drawn on it!
results = model.predict('C:/Users/itism/Documents/PROJECTS/drone/jj2.jpg', save=True)

# The results will be saved in a new 'runs/detect/predict' folder.
print("Prediction saved!")