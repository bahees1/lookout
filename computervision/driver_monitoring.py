import cv2
import mediapipe as mp
import numpy as np
import time
from pathlib import Path
from behaviour_monitoring import select_driver, calculate_EAR, left_eye_EAR, right_eye_EAR, calculate_MAR, mouth_MAR, detect_eye_closure, detect_prolonged_closure, detect_yawning, calculate_head_pose, detect_head_distraction, stabilize_yaw, detect_prolonged_head_distraction

# Initialize MediaPipe Face Landmarker
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

model_path = Path(__file__).resolve().parent / "models" / "face_landmarker.task"

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=str(model_path)),
    running_mode=VisionRunningMode.VIDEO,
    num_faces=3
)

# initialize external USB Camera
# when cam plugged in it automatically became cam index 0, and laptop webcam became 1
cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("ERROR: Webcam could not be opened.")
    exit()

#give some time for arducam to initialize before checking for frame
time.sleep(2.0)

start_time = time.monotonic()

#tracking eye closure
closure_start_time = None
#track yawn
yawn_start_time = None
# track prev yaw for stabilization
previous_yaw = None
# track head distraction
distraction_start_time = None
#initialize facial landmark detector
with FaceLandmarker.create_from_options(options) as detector:

    #continuously capture frames from camera feed
    while True:

        #retrieve the frame
        success, frame = cam.read()

        if not success:
            print("ERROR: Frame could not be captured.")
            break

        # mirror the image horizontally
        frame = cv2.flip(frame, 1)
        #rotate for when we use it upside down for cable comfort
        #frame = cv2.flip(frame, -1)

        
        #convert OpenCV BGR frame to RGB fro MediaPipe processing
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format = mp.ImageFormat.SRGB,
            data = rgb_frame
        )

        timestamp_ms = int((time.monotonic() - start_time) * 1000)

        #process frame using MediaPipe
        result = detector.detect_for_video(image, timestamp_ms)

        #select the driver from all the faces found
        frame_height, frame_width = frame.shape[:2]

        driver_face = select_driver(
            result.face_landmarks,
            frame_width,
            frame_height
        )


        # setting up transparent box for text
        x, y, w, h = 10, 10, 530, 570
        sub_img = frame[y:y+h, x:x+w]
        rect = np.ones(sub_img.shape, dtype=np.uint8) * 20

        res = cv2.addWeighted(sub_img, 0.5, rect, 0.5, 1.0)

        # Putting the image back to its position
        frame[y:y+h, x:x+w] = res

        if driver_face is not None:
            face_landmarks = driver_face

            #calculate EAR of both eyes
            left_EAR = calculate_EAR(face_landmarks, left_eye_EAR, frame_width, frame_height)
            right_EAR = calculate_EAR(face_landmarks, right_eye_EAR, frame_width, frame_height)

            #calculate MAR of mouth
            MAR = calculate_MAR(face_landmarks, mouth_MAR, frame_width, frame_height)
            
            #calculate driver head position
            head_pose = calculate_head_pose(face_landmarks, frame_width, frame_height)
            #avg EAR of both eyes
            avg_EAR = (left_EAR + right_EAR) / 2

            #eyes open or closed
            eye_status = detect_eye_closure(avg_EAR)

            #get current time
            current_time = time.monotonic()

            #see if eyes have been closed
            eye_status, closure_start_time, closure_duration = detect_prolonged_closure(eye_status, closure_start_time, current_time)
            yawn_status, yawn_start_time, yawn_duration = detect_yawning(MAR, yawn_start_time, current_time)

            # disp eye EAR measurements on the webcam frame
            cv2.putText(frame, f"LEFT eye EAR: {left_EAR: .3f}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Right eye EAR: {right_EAR: .3f}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(frame, f"Average EAR: {avg_EAR: .3f}", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            #disp mouth MAR on webcam frame
            cv2.putText(frame, f"Mouth Aspect Ratio: {MAR: .3f}", (20, 170),cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # display head orientation if estimation succeeds
            if head_pose is not None:
                pitch, yaw, roll = head_pose

                raw_yaw = yaw

                yaw = stabilize_yaw(yaw, previous_yaw)

                #store the new stabilized yaw for the next frames yaw
                previous_yaw = yaw
                #head pose display
                head_direction, direction_colour = detect_head_distraction(pitch, yaw)
            
                # measure how long driver has been looking away
                distraction_status, distraction_start_time, distraction_duration, distraction_colour = detect_prolonged_head_distraction(head_direction, distraction_start_time, current_time)
                cv2.putText(frame, f"Yaw: {yaw:.1f}", (20, 400),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.putText(frame, f"Pitch: {pitch:.1f}", (20, 430),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

                cv2.putText(frame, f"Roll: {roll:.1f}", (20, 460),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                
                cv2.putText(frame, f"Direction: {head_direction}", (20, 490),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, direction_colour, 2)
                
                #display head distraction levels
            else:
                previous_yaw = None

            #disp if eyes closed or open (colour coded)
            if eye_status == "PROLONGED CLOSURE":
                eye_colour = (0, 0, 255)
            elif eye_status == "CLOSED":
                eye_colour = (0, 255, 255)
            else:
                eye_colour = (0, 255, 0)

            if yawn_status == "YAWNING":
                yawn_colour = (0, 0, 255)
            elif yawn_status == "MOUTH OPEN":
                yawn_colour = (0, 255, 255)
            else:
                yawn_colour = (0, 255, 0)

            cv2.putText(frame, f"Eye Status: {eye_status}", (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, eye_colour, 2)
            cv2.putText(frame, f"Closure Duration: {closure_duration:.2f}s", (20, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.7, eye_colour, 2)

            cv2.putText(frame, f"Mouth Status: {yawn_status}", (20, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.7, yawn_colour, 2)
            cv2.putText(frame, f"Mouth Open Duration: {yawn_duration:.2f}s", (20, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.7, yawn_colour, 2)

            cv2.putText(frame, f"Distraction: {distraction_status}", (20,520), cv2.FONT_HERSHEY_SIMPLEX, 0.7, distraction_colour, 2)
            cv2.putText(frame, f"Distraction Duration: {distraction_duration:.2f}s", (20,550), cv2.FONT_HERSHEY_SIMPLEX, 0.7, distraction_colour, 2)
            

            #landmark indices used to measure eye opening from mediapipe
            right_eye_indices = [
                33, 7, 163, 144, 145, 153, 154, 155, 133,
                246, 161, 160, 159, 158, 157, 173
            ]

            left_eye_indices = [
                263, 249, 390, 373, 374, 380, 381, 382, 362,
                466, 388, 387, 386, 385, 384, 398
            ]

            #mouth landmarks, outlining outer
            mouth_outer_indices = [
                61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
                409, 270, 269, 267, 0, 37, 39, 40, 185
            ]

            # outlining the inner lips
            mouth_inner_indices = [
                78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308,
                415, 310, 311, 312, 13, 82, 81, 80, 191
            ]

            # combining both mouth landmarks into one collection
            mouth_indices = set(mouth_outer_indices + mouth_inner_indices)
            # loop through each landmark detected by MediaPipe
            for landmark in face_landmarks:
                
                #landmark coordinates are normalized
                #convert to pixels based on frame dimensions
                x = int(landmark.x * frame_width)
                y = int(landmark.y * frame_height)
                
                #draw a tiny green circle at each of the landmarks
                cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

            #highlight the selected eye landmarks in blue
            for i_eye in left_eye_indices + right_eye_indices:
                landmark = face_landmarks[i_eye]
                x = int(landmark.x * frame_width)
                y = int(landmark.y * frame_height)

                cv2.circle(frame, (x, y), 2, (255, 255, 0), -1)
            
            #highlight the selected eye landmarks in blue
            for i_mouth in mouth_indices:
                landmark = face_landmarks[i_mouth]
                x = int(landmark.x * frame_width)
                y = int(landmark.y * frame_height)
                
                cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)


            #text in top left when face is detected
            cv2.putText(
                frame,
                "DRIVER DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )
        #if len(result.face_landmarks) < 0, then theres no face, so disp that top left
        else:
            ### VARIABLES THAT NEED TO BE RESET
            closure_start_time = None
            closure_duration = 0.0
            yawn_start_time = None 
            yawn_duration = 0.0
            previous_yaw = None
            distraction_start_time = None
            distraction_duration = 0.0
            distraction_status = "UNKNOWN"

            cv2.putText(
                frame,
                "DRIVER NOT DETECTED",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )


        #display the webcam frame
        cv2.imshow("Lookout - Driver Monitoring", frame)

        #exit when user presses q
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

#release all resources
cam.release()
cv2.destroyAllWindows()