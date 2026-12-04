import math
import cv2
import numpy as np
#using landmarks chosen for left and right eye
#choosing the six points needed for EAR (flipping them because img is flipped)
right_eye_EAR = [362, 385, 387, 263, 373, 380]
left_eye_EAR = [33, 160, 158, 133, 153, 144]

#same idea for mouth, but focus on inner lip landmarks
mouth_MAR = [61, 81, 311, 291, 402, 178]

#select the drivers face, not passengers
def select_driver(faces, frame_width, frame_height):
    #driver should be on left side of cam feed
    DRIVER_REGION_LIMIT = 0.70

    #min face width relative to frame
    MIN_FACE_WIDTH = 0.15

    driver_face = None
    largest_face_width = 0

    for face_landmarks in faces:
        # find the horizontal boundaries of the face
        x_coords = [landmark.x for landmark in face_landmarks]

        min_x = min(x_coords)
        max_x = max(x_coords)

        face_width = max_x - min_x
        face_center_x = (min_x + max_x) / 2

        #ignore faces outside the drivers region
        if face_center_x > DRIVER_REGION_LIMIT:
            continue
        
        #if face too small, assume its the backseat passenger
        if face_width < MIN_FACE_WIDTH:
            continue
        
        #choose the biggest face
        if face_width > largest_face_width:
            largest_face_width = face_width
            driver_face = face_landmarks

    
    return driver_face

#calculare the dist. between two landmarks
def calculate_distance(point1, point2, frame_width, frame_height):
#find horizontal and vertical difference
    x_diff = (point2.x - point1.x) * frame_width
    y_diff = (point2.y - point1.y) * frame_height
    # calculate the euclidean distance
    distance = math.sqrt(x_diff ** 2 + y_diff ** 2)

    return distance

# calculate EAR using the six landmarks
def calculate_EAR(face_landmarks, eye_indices, frame_width, frame_height):

    #extract the landmarks
    p1 = face_landmarks[eye_indices[0]]
    p2 = face_landmarks[eye_indices[1]]
    p3 = face_landmarks[eye_indices[2]]
    p4 = face_landmarks[eye_indices[3]]
    p5 = face_landmarks[eye_indices[4]]
    p6 = face_landmarks[eye_indices[5]]

    #calculate two vert distances between eyelids
    vertical_d1 = calculate_distance(p2, p6, frame_width, frame_height)
    vertical_d2 = calculate_distance(p3, p5, frame_width, frame_height)

    #horizontal dist between eye corners
    horizontal_d = calculate_distance(p1, p4, frame_width, frame_height)

    #avoid division by zero if landmarks are overlapping
    if horizontal_d == 0:
        return 0.0

    #calculate the EAR
    EAR = (vertical_d1 + vertical_d2) / (2 * horizontal_d)

    return EAR

def calculate_MAR(face_landmarks, mouth_indices, frame_width, frame_height):
    p1 = face_landmarks[mouth_indices[0]]
    p2 = face_landmarks[mouth_indices[1]]
    p3 = face_landmarks[mouth_indices[2]]
    p4 = face_landmarks[mouth_indices[3]]
    p5 = face_landmarks[mouth_indices[4]]
    p6 = face_landmarks[mouth_indices[5]]



    # calculate two vertical distances between the lips
    vertical_d1 = calculate_distance(p2, p6, frame_width, frame_height)
    vertical_d2 = calculate_distance(p3, p5, frame_width, frame_height)

    # horizontal distance between mouth corners
    horizontal_d = calculate_distance(p1, p4, frame_width, frame_height)

    # avoid 0 division
    if horizontal_d == 0:
        return 0.0

    # mouth aspect ratio
    mar = (vertical_d1 + vertical_d2) / (2 * horizontal_d)

    return mar




# threshold used to compare
EAR_THRESHOLD = 0.12
EYE_CLOSURE_DURATION = 2.5

MAR_THRESHOLD = 0.3
YAWN_THRESHOLD = 1.5

#head distraction thresholds
YAW_THRESHOLD = 30.0
PITCH_THRESHOLD = 20.0
#PITCH_UP_THRESHOLD = -25.0
HEAD_DISTRACTION_DURATION = 2.0

# determing if open or close
def detect_eye_closure(average_EAR):
    # compare avg EAR aagainst the threshold
    if average_EAR < EAR_THRESHOLD:
        return "CLOSED"
    
    #else return open
    return "OPEN"

def detect_prolonged_closure(eye_status, closure_start_time, current_time):

    #reset when eyes are opened
    if eye_status == "OPEN":
        return "OPEN", None, 0.0
    #start timeing when eyes closed
    if closure_start_time is None:
        closure_start_time = current_time
    
    #measure how long eyes closed
    closure_duration = current_time - closure_start_time

    #check if closed too long
    if closure_duration >= EYE_CLOSURE_DURATION:
        return "PROLONGED CLOSURE", closure_start_time, closure_duration

    return "CLOSED", closure_start_time, closure_duration



#recognizing yawn
def detect_yawning(mar, yawn_start_time, current_time):
    #reset when below threshold
    if mar < MAR_THRESHOLD:
        return "NORMAL", None, 0.0
    
    #start time when mouth first opens wide
    if yawn_start_time is None:
        yawn_start_time = current_time
    
    #measure how long mouth open
    yawn_duration = current_time - yawn_start_time

    #check weather the mouth has been open past threshold
    if yawn_duration >= YAWN_THRESHOLD:
        return "YAWNING", yawn_start_time, yawn_duration
    
    return "MOUTH OPEN", yawn_start_time, yawn_duration

#estimate driver head orientation
def calculate_head_pose(face_landmarks, frame_width, frame_height):

    #select landmarks for head pose estimation
    landmark_indices = [1, 152, 33, 263, 61, 291]

    #convert facial landmarks into pixel coordinates
    image_points = []

    for index in landmark_indices:
        landmark = face_landmarks[index]

        x = landmark.x * frame_width
        y = landmark.y * frame_height
        
        image_points.append([x, y])

    image_points = np.array(image_points, dtype=np.float64)

    #approximate 3D position of facial features
    model_points = np.array([
        [0.0, 0.0, 0.0],          # nose
        [0.0, 330.0, 65.0],     # chin
        [-225.0, -170.0, 135.0],  # left eye corner
        [225.0, -170.0, 135.0],   # right eye corner
        [-150.0, 150.0, 125.0], # left mouth corner
        [150.0, 150.0, 125.0]   # right mouth corner

    ], dtype=np.float64)

    #approximate cam focal length
    focal_length = frame_width

    # create the cam matrix
    cam_matrix = np.array([
        [focal_length, 0, frame_width / 2],
        [0, focal_length, frame_height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    #assume no distortion for now in lens
    distortion_coefficients = np.zeros((4, 1))

    #estimate head rotation and position (main opencv used for pose estimation)
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points,
        image_points,
        cam_matrix,
        distortion_coefficients,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    #return nothing if estimation fails
    if not success:
        return None

    #convert rotation vector into a rotation matrix
    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    #extract yaw pitch roll angles in deg
    angles = cv2.RQDecomp3x3(rotation_matrix)[0]
    pitch = angles[0]
    yaw = angles[1]
    roll = angles[2]


    return pitch, yaw, roll

#avoid sudden yaw direction changes when facing extreme left or extreme right
def stabilize_yaw(yaw, previous_yaw):
    # if no prev measurements to compare with
    if previous_yaw is None:
        return yaw
    
    # check if both measurements show sideways rotation
    if abs(previous_yaw) > YAW_THRESHOLD and abs(yaw) > YAW_THRESHOLD:

        #check if current and previous yaw's directioon changed
        # if the product of both is negative, we know they hold opposing signs, representing a change
        if previous_yaw * yaw < 0:
            #change direction of current yaw to the previous_yaw's direction
            if previous_yaw > 0:
                yaw = abs(yaw)
            else:
                yaw = -abs(yaw)
    
    return yaw


def detect_head_distraction(pitch, yaw):
    #check if driver looking left (positive yaw left)
    
    if yaw > YAW_THRESHOLD:
        direction_colour = (0, 255, 255)
        return "LOOKING LEFT", direction_colour
    
    # check if looking right (negative yaw)
    if yaw < -YAW_THRESHOLD:
        direction_colour = (0, 255, 255)
        return "LOOKING RIGHT", direction_colour

    #looking down (positive pitch)
    if pitch > PITCH_THRESHOLD:
        direction_colour = (0, 255, 255)
        return "LOOKING DOWN", direction_colour
    
    #looking up (neg pitch)
    if pitch < -PITCH_THRESHOLD:
        direction_colour = (0, 255, 255)
        return "LOOKING UP", direction_colour

    #otherwise forawrd facing

    direction_colour = (0, 255, 0)
    return "FORWARD", direction_colour

# detect duration of driver looking away
def detect_prolonged_head_distraction(head_direction, distraction_start_time, current_time):
    #reset timer when driver facing forward
    if head_direction == "FORWARD":
        colour = (0, 255, 0)
        return "NORMAL", None, 0.0, colour
    
    #start time if they're not facing forward
    if distraction_start_time is None:
        distraction_start_time = current_time

    #measure how long driver has been distracted
    distraction_duration = current_time - distraction_start_time

    # check if driver has been distracted past threshold
    if distraction_duration >= HEAD_DISTRACTION_DURATION:
        colour = (0, 0, 255)
        return "PROLONGED DISTRACTION", distraction_start_time, distraction_duration, colour
    
    colour = (0, 255, 255)
    return "MILD DISTRACTION", distraction_start_time, distraction_duration, colour
