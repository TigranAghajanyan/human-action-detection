"""Turn 17 COCO body keypoints into the 23 features used by the classifier."""
import math

import numpy as np


def interpolate_keypoints(keypoints):
    """
    Interpolate missing keypoints (where values are [0, 0]) based on neighboring keypoints.

    Args:
        keypoints (np.array): Array of shape (17, 2) containing (x, y) coordinates of keypoints.

    Returns:
        keypoints (np.array): Array with interpolated values for missing keypoints.
    """
    # Define connections between keypoints for interpolation
    connections = [
        (0, 1, 2),   # Nose -> Left Eye -> Right Eye
        (1, 3, 5),   # Left Eye -> Left Ear -> Left Shoulder
        (2, 4, 6),   # Right Eye -> Right Ear -> Right Shoulder
        (5, 7, 9),   # Left Shoulder -> Left Elbow -> Left Wrist
        (6, 8, 10),  # Right Shoulder -> Right Elbow -> Right Wrist
        (5, 6, 11),  # Left Shoulder -> Right Shoulder -> Left Hip
        (6, 5, 12),  # Right Shoulder -> Left Shoulder -> Right Hip
        (11, 13, 15),# Left Hip -> Left Knee -> Left Ankle
        (12, 14, 16) # Right Hip -> Right Knee -> Right Ankle
    ]

    for a, b, c in connections:
        if np.all(keypoints[a] == 0) and np.any(keypoints[b] != 0) and np.any(keypoints[c] != 0):
            # Interpolate keypoint a based on b and c
            keypoints[a] = (keypoints[b] + keypoints[c]) / 2
        elif np.all(keypoints[b] == 0) and np.any(keypoints[a] != 0) and np.any(keypoints[c] != 0):
            # Interpolate keypoint b based on a and c
            keypoints[b] = (keypoints[a] + keypoints[c]) / 2
        elif np.all(keypoints[c] == 0) and np.any(keypoints[a] != 0) and np.any(keypoints[b] != 0):
            # Interpolate keypoint c based on a and b
            keypoints[c] = (keypoints[a] + keypoints[b]) / 2

    return keypoints


def normalize_features(features, feature_ranges):
    """
    Normalize features using Min-Max scaling.

    Args:
        features (dict): Dictionary of extracted features.
        feature_ranges (dict): Dictionary containing the min and max values for each feature.

    Returns:
        normalized_features (dict): Dictionary of normalized features.
    """
    normalized_features = {}
    for key, value in features.items():
        if key in feature_ranges:
            min_val, max_val = feature_ranges[key]
            if max_val != min_val:  # Avoid division by zero
                normalized_features[key] = (value - min_val) / (max_val - min_val)
            else:
                normalized_features[key] = 0.0  # If min == max, set to 0
        else:
            normalized_features[key] = value  # If no range is provided, keep the original value

    return normalized_features


def calculate_vertical_angle(joint, midpoint):
    """
    Calculate the angle between the line connecting the joint to the midpoint and the vertical line.

    Args:
        joint (np.array): (x, y) coordinates of the joint.
        midpoint (np.array): (x, y) coordinates of the midpoint.

    Returns:
        angle (float): Angle in degrees.
    """
    # Calculate the vector from the midpoint to the joint
    dx = joint[0] - midpoint[0]
    dy = joint[1] - midpoint[1]

    # Calculate the angle between the vector and the vertical line
    if dx == 0:  # Joint is directly above or below the midpoint
        return 0.0 if dy >= 0 else 180.0
    else:
        angle = math.degrees(math.atan2(dx, dy))  # Angle from vertical
        return angle if angle >= 0 else angle + 360


def extract_features(keypoints, normalize=True):
    """
    Extract features from keypoints, including coordinates, angles, and distances.
    Handle missing keypoints by interpolation if less than 15% are missing.
    Optionally normalize features by bounding box height and width.

    Args:
        keypoints (np.array): Array of shape (17, 2) containing (x, y) coordinates of keypoints.
        normalize (bool): Whether to normalize features.

    Returns:
        features (dict): Dictionary of extracted features with labels.
        valid (bool): True if keypoints are valid, False otherwise.
    """
    # Check for missing keypoints (coordinates with [0, 0])
    missing = np.all(keypoints == 0, axis=1)
    missing_count = np.sum(missing)

    # If more than 15% of keypoints are missing, skip this person
    if missing_count / len(keypoints) > 0.15:
        return None, False

    # Interpolate missing keypoints
    if missing_count > 0:
        keypoints = interpolate_keypoints(keypoints)

    # Initialize features dictionary
    features = {}
    # Calculate bounding box dimensions
    x_coords = keypoints[:, 0]
    y_coords = keypoints[:, 1]
    box_width = np.max(x_coords) - np.min(x_coords)
    box_height = np.max(y_coords) - np.min(y_coords)

    # Calculate angles
    def calculate_angle(a, b, c):
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        ba = a - b
        bc = c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)  # Ensure valid range for arccos
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)

    # Calculate distances
    def calculate_distance(a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    # Define keypoint indices (COCO format)
    NOSE = 0
    LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
    LEFT_ELBOW, RIGHT_ELBOW = 7, 8
    LEFT_WRIST, RIGHT_WRIST = 9, 10
    LEFT_HIP, RIGHT_HIP = 11, 12
    LEFT_KNEE, RIGHT_KNEE = 13, 14
    LEFT_ANKLE, RIGHT_ANKLE = 15, 16

    # Calculate the midpoint of the bounding box (e.g., midpoint between shoulders)
    midpoint = (keypoints[LEFT_SHOULDER] + keypoints[RIGHT_SHOULDER]) / 2

    # Calculate angles
    left_elbow_angle = calculate_angle(keypoints[LEFT_SHOULDER], keypoints[LEFT_ELBOW], keypoints[LEFT_WRIST])
    right_elbow_angle = calculate_angle(keypoints[RIGHT_SHOULDER], keypoints[RIGHT_ELBOW], keypoints[RIGHT_WRIST])
    left_knee_angle = calculate_angle(keypoints[LEFT_HIP], keypoints[LEFT_KNEE], keypoints[LEFT_ANKLE])
    right_knee_angle = calculate_angle(keypoints[RIGHT_HIP], keypoints[RIGHT_KNEE], keypoints[RIGHT_ANKLE])
    torso_angle = calculate_angle(keypoints[LEFT_SHOULDER], keypoints[LEFT_HIP], keypoints[RIGHT_HIP])

    # Add angles to features
    features["left_elbow_angle"] = left_elbow_angle
    features["right_elbow_angle"] = right_elbow_angle
    features["left_knee_angle"] = left_knee_angle
    features["right_knee_angle"] = right_knee_angle
    features["torso_angle"] = torso_angle

    # Calculate distances (normalized by bounding box dimensions)
    shoulder_width = calculate_distance(keypoints[LEFT_SHOULDER], keypoints[RIGHT_SHOULDER]) / box_width
    hip_width = calculate_distance(keypoints[LEFT_HIP], keypoints[RIGHT_HIP]) / box_width
    torso_length = calculate_distance(keypoints[LEFT_SHOULDER], keypoints[LEFT_HIP]) / box_height
    arm_length = (calculate_distance(keypoints[LEFT_SHOULDER], keypoints[LEFT_ELBOW]) + calculate_distance(keypoints[LEFT_ELBOW], keypoints[LEFT_WRIST])) / box_height
    leg_length = (calculate_distance(keypoints[LEFT_HIP], keypoints[LEFT_KNEE]) + calculate_distance(keypoints[LEFT_KNEE], keypoints[LEFT_ANKLE])) / box_height

    # Add distances to features
    features["shoulder_width"] = shoulder_width
    features["hip_width"] = hip_width
    features["torso_length"] = torso_length
    features["arm_length"] = arm_length
    features["leg_length"] = leg_length

    # Calculate vertical angles for each joint
    features["nose_vertical_angle"] = calculate_vertical_angle(keypoints[NOSE], midpoint)
    features["left_shoulder_vertical_angle"] = calculate_vertical_angle(keypoints[LEFT_SHOULDER], midpoint)
    features["right_shoulder_vertical_angle"] = calculate_vertical_angle(keypoints[RIGHT_SHOULDER], midpoint)
    features["left_elbow_vertical_angle"] = calculate_vertical_angle(keypoints[LEFT_ELBOW], midpoint)
    features["right_elbow_vertical_angle"] = calculate_vertical_angle(keypoints[RIGHT_ELBOW], midpoint)
    features["left_wrist_vertical_angle"] = calculate_vertical_angle(keypoints[LEFT_WRIST], midpoint)
    features["right_wrist_vertical_angle"] = calculate_vertical_angle(keypoints[RIGHT_WRIST], midpoint)
    features["left_hip_vertical_angle"] = calculate_vertical_angle(keypoints[LEFT_HIP], midpoint)
    features["right_hip_vertical_angle"] = calculate_vertical_angle(keypoints[RIGHT_HIP], midpoint)
    features["left_knee_vertical_angle"] = calculate_vertical_angle(keypoints[LEFT_KNEE], midpoint)
    features["right_knee_vertical_angle"] = calculate_vertical_angle(keypoints[RIGHT_KNEE], midpoint)
    features["left_ankle_vertical_angle"] = calculate_vertical_angle(keypoints[LEFT_ANKLE], midpoint)
    features["right_ankle_vertical_angle"] = calculate_vertical_angle(keypoints[RIGHT_ANKLE], midpoint)

    # Normalize features if required
    if normalize:
        # Define feature ranges for normalization (min, max)
        feature_ranges = {
            "left_elbow_angle": (0, 180),
            "right_elbow_angle": (0, 180),
            "left_knee_angle": (0, 180),
            "right_knee_angle": (0, 180),
            "torso_angle": (0, 180),
            "shoulder_width": (0, 1),  # Normalized by box width
            "hip_width": (0, 1),       # Normalized by box width
            "torso_length": (0, 1),    # Normalized by box height
            "arm_length": (0, 1),      # Normalized by box height
            "leg_length": (0, 1),      # Normalized by box height
            "nose_vertical_angle": (0, 360),
            "left_shoulder_vertical_angle": (0, 360),
            "right_shoulder_vertical_angle": (0, 360),
            "left_elbow_vertical_angle": (0, 360),
            "right_elbow_vertical_angle": (0, 360),
            "left_wrist_vertical_angle": (0, 360),
            "right_wrist_vertical_angle": (0, 360),
            "left_hip_vertical_angle": (0, 360),
            "right_hip_vertical_angle": (0, 360),
            "left_knee_vertical_angle": (0, 360),
            "right_knee_vertical_angle": (0, 360),
            "left_ankle_vertical_angle": (0, 360),
            "right_ankle_vertical_angle": (0, 360),
        }
        features = normalize_features(features, feature_ranges)

    return features, True


# def process_images_from_folders(root_folder, output_file):
    """
    Process images from folders, extract features, and save them to a CSV file.

    Args:
        root_folder (str): Path to the root folder containing action subfolders.
        output_file (str): Path to the output CSV file.
    """
    # Initialize a list to store features for all images
    all_features = []

    # Define column names for the dataset
    columns = [
        "left_elbow_angle", "right_elbow_angle", "left_knee_angle", "right_knee_angle", "torso_angle",
        "shoulder_width", "hip_width", "torso_length", "arm_length", "leg_length",
        'nose_vertical_angle', "left_shoulder_vertical_angle" , "right_shoulder_vertical_angle" ,
        "left_elbow_vertical_angle", "right_elbow_vertical_angle", "left_wrist_vertical_angle",
        "right_wrist_vertical_angle",   "left_hip_vertical_angle",  "right_hip_vertical_angle",
        "left_knee_vertical_angle",   "right_knee_vertical_angle",  "left_ankle_vertical_angle",
        "right_ankle_vertical_angle",
        "action"  # Action label
    ]

    # Iterate through each action folder
    for action in os.listdir(root_folder):
        action_folder = os.path.join(root_folder, action)
        if not os.path.isdir(action_folder):
            continue  # Skip if it's not a folder

        # Iterate through each image in the action folder
        for image_name in tqdm(os.listdir(action_folder), desc=f"Processing {action}"):
            image_path = os.path.join(action_folder, image_name)

            # Load the image
            image = cv2.imread(image_path)
            if image is None:
                continue

            # Perform inference
            results = model(image)

            # Extract features for each person in the image
            for result in results:
                keypoints = result.keypoints.xy.cpu().numpy()  # Get keypoints (num_people, 17, 2)
                for person in keypoints:
                    try:
                        features, valid = extract_features(person, normalize=True)
                        if valid:
                            # Add the action label to the features dictionary
                            features["action"] = action

                            # Convert the features dictionary to a list in the correct order
                            feature_list = [features[col] for col in columns]
                            all_features.append(feature_list)  # Add features to the list
                    except Exception as e:
                        continue

    # Convert the list of features to a DataFrame
    df = pd.DataFrame(all_features, columns=columns)

    # Save the DataFrame to a CSV file
    df.to_csv(output_file, index=False)
