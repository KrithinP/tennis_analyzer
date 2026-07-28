from ultralytics import YOLO
import cv2
import pickle
import sys
sys.path.append('../')
from utils import measure_distance,get_center_of_bbox


class PlayerTracker:
    def __init__(self, model_path):
        self.model = YOLO(model_path)  # load a pretrained YOLOv8x model

    def choose_and_filter_players(self, court_keypoints, player_detections):
        player_detections_first_frame = player_detections[0]
        chosen_player = self.choose_players(court_keypoints, player_detections_first_frame)
        filtered_player_detections = []
        for player_dict in player_detections:
            filtered_dict = {track_id: bbox for track_id, bbox in player_dict.items() if track_id in chosen_player}
            filtered_player_detections.append(filtered_dict)
        return filtered_player_detections

    def choose_players(self, court_keypoints, player_dict):
        distances=[]
        for track_id, bbox in player_dict.items():
            player_center = get_center_of_bbox(bbox)

            min_distance = float('inf')
            for i in range(0, len(court_keypoints), 2):
                court_keypoint = (court_keypoints[i], court_keypoints[i+1])
                distance = measure_distance(player_center, court_keypoint)
                if distance < min_distance:
                    min_distance = min(min_distance, distance)
            distances.append((track_id,min_distance))

        # Now we sort the distances in ascending order
        distances.sort(key=lambda x: x[1])
        #Choosing the 2 players with minimum distance to court keypoints
        chosen_players = [distances[0][0],distances[1][0]]
        return chosen_players
           

    def detect_frames(self, frames, read_from_stub=False, stub_path=None):
        player_detections = []

        if read_from_stub and stub_path != None:
            with open(stub_path,'rb') as f:
                player_detections = pickle.load(f)
            return player_detections
        

        for frame in frames:
            player_dict = self.detect_frame(frame)
            player_detections.append(player_dict)

        if stub_path != None:
            with open(stub_path,'wb') as f:
                    pickle.dump(player_detections,f)

        return player_detections



    def detect_frame(self, frame):
        results = self.model.track(frame,persist=True)[0]  # running it on the image/frame we have
        id_name_dict = results.names

        player_dict={}
        for box in results.boxes:   #result 0 is basically searching for persons
            track_id =int(box.id.tolist()[0]) #Getting the track id
            result = box.xyxy.tolist()[0]  #Bounding box coordinates in xyxy format
            object_class_id = int(box.cls.tolist()[0]) #Getting the class id
            object_class_name = id_name_dict[object_class_id] #Getting the class name

            if object_class_name =='person':
                player_dict[track_id]=result

        return player_dict


    def draw_bboxes(self, video_frames, player_detections):
        output_video_frames = []
        for frame, player_dict in zip(video_frames, player_detections):
            # Draw bounding boxes on the frame
            for track_id, bbox in player_dict.items():
                x1, y1, x2, y2 = map(int, bbox)
                cv2.putText(frame, f"Player ID : {track_id}",(int(bbox[0]),int(bbox[1] -10)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 0), 2)#2 means thickness of rectangle border
            output_video_frames.append(frame) 
        return output_video_frames