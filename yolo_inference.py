from ultralytics import YOLO

model = YOLO("yolov8x")  # load a pretrained YOLOv8n model, x is extra large

result =model.track('input_videos/input_video.mp4', save=True)  # running it on the image/video we have

print (result)

print("boxes:") #These are the bounding boxes

for box in result[0].boxes:   #result 0 is basically searching for persons
    print(box)

    

