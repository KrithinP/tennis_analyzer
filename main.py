from utils import ( read_video, 
                  save_video)
from court_line_detector import CourtLineDetector
from trackers import PlayerTracker
from trackers import BallTracker
from mini_court import MiniCourt
import cv2

def main():
     
     # Read input video
     input_video_path ='input_videos/input_video.mp4'
     video_frames = read_video(input_video_path)

     #Detecting the players and ball in the video frames

     player_tracker = PlayerTracker(model_path='yolov8x')
     ball_tracker = BallTracker(model_path='models/yolov5_last.pt')

     player_detections = player_tracker.detect_frames(video_frames
                                                      ,read_from_stub=True
                                                      ,stub_path='tracker_stubs/player_detections.pkl'
                                                      )
     
     ball_detections = ball_tracker.detect_frames(video_frames
                                                  ,read_from_stub=True
                                                  ,stub_path='tracker_stubs/ball_detections.pkl'
                                                  )
     
     ball_detections = ball_tracker.interpolate_ball_positions(ball_detections)
     
     #Detecting court lines keypoints in the video frames
   
     court_line_detector = CourtLineDetector(model_path='models/keypoints_model.pth')
     court_keypoints = court_line_detector.predict(video_frames[0]) #Predicting on the first frame only for simplicity


     # def choose_and_filter_players(self, court_keypoints, player_detections):
     #      player_detections_first_frame = player_detections[0]
     #      chosen_player = self.choose_players(court_keypoints, player_detections_first_frame)

     # def choose_players(self, court_keypoints, player_dict):
     #      #Implement logic to choose players based on court keypoints and player positions
     #      distances=[]

     #      for track_id, bbox in player_dict.items():
     #           x1, y1, x2, y2 = map(int, bbox)
     #           player_center_x = (x1 + x2) / 2
     #           player_center_y = (y1 + y2) / 2

     #           court_center_x = (court_keypoints[0] + court_keypoints[2]) / 2
     #           court_center_y = (court_keypoints[1] + court_keypoints[3]) / 2

     #           distance = ((player_center_x - court_center_x) ** 2 + (player_center_y - court_center_y) ** 2) ** 0.5
     #           distances.append((distance, track_id))

     #Choosing players
     player_detections = player_tracker.choose_and_filter_players(court_keypoints,player_detections)

     #MiniCourt
     mini_court = MiniCourt(video_frames[0])

     

     #Drawing output 

     #Drawing player bounding boxes on frames
     output_video_frames = player_tracker.draw_bboxes(video_frames,player_detections)
     #Drawing ball bounding boxes on frames
     output_video_frames = ball_tracker.draw_bboxes(output_video_frames,ball_detections)

     #Drawing court keypoints on frames
     output_video_frames = court_line_detector.draw_keypoints_on_video(output_video_frames,court_keypoints)

     #Draw MiniCourt
     output_video_frames = mini_court.draw_mini_court(output_video_frames) 
     print("Mini court drawn on video frames")

     #Draw fram number on top left corner 
     for idx, frame in enumerate(output_video_frames):
          cv2.putText(frame, f"Frame: {idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
      

     #Save output video with detections

     save_video(output_video_frames,'output_videos/output_video.avi')

if __name__ == "__main__":
    main()