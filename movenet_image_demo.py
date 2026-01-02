import tensorflow as tf
import tensorflow_hub as hub
import cv2
import numpy as np
import os
import argparse

# 17 keypoints in MoveNet order
KEYPOINT_NAMES = [
    'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
    'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
]

# Skeleton connections
KEYPOINT_EDGES = [
    (0, 1), (0, 2), (1, 3), (2, 4), (0, 5), (0, 6),
    (5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11),
    (6, 12), (11, 13), (13, 15), (12, 14), (14, 16)
]

def load_movenet(model_name="lightning"):
    """Load MoveNet model from TF Hub"""
    if model_name == "lightning":
        hub_url = "https://tfhub.dev/google/movenet/singlepose/lightning/4"
        input_size = 192
    elif model_name == "thunder":
        hub_url = "https://tfhub.dev/google/movenet/singlepose/thunder/4"
        input_size = 256
    else:
        raise ValueError("model_name must be 'lightning' or 'thunder'")

    module = hub.load(hub_url)
    movenet = module.signatures['serving_default']
    return movenet, input_size

def run_inference(movenet, image, input_size):
    """Run inference on a single RGB image"""
    # Resize and pad while preserving aspect ratio
    input_image = tf.expand_dims(image, axis=0)
    input_image = tf.image.resize_with_pad(input_image, input_size, input_size)

    # Model expects int32
    input_image = tf.cast(input_image, dtype=tf.int32)

    # Run model
    outputs = movenet(input_image)
    keypoints = outputs['output_0'].numpy()  # Shape: [1, 1, 17, 3] -> (y, x, score)

    return keypoints[0, 0, :, :]  # Return [17, 3]

def draw_keypoints_and_skeleton(image, keypoints, threshold=0.3):
    """Draw skeleton and keypoints on the original image"""
    overlay = image.copy()
    h, w = image.shape[:2]

    # Keypoints are normalized [0,1] relative to the padded input size
    # Scale back to original image dimensions
    keypoints[:, 0] *= h  # y
    keypoints[:, 1] *= w  # x

    # Draw skeleton
    for (i, j) in KEYPOINT_EDGES:
        if keypoints[i, 2] > threshold and keypoints[j, 2] > threshold:
            cv2.line(overlay,
                     (int(keypoints[i, 1]), int(keypoints[i, 0])),
                     (int(keypoints[j, 1]), int(keypoints[j, 0])),
                     (0, 255, 255), 4)  # Yellow lines

    # Draw keypoints
    for kp in keypoints:
        if kp[2] > threshold:
            cv2.circle(overlay, (int(kp[1]), int(kp[0])), 8, (0, 0, 255), -1)  # Red circles

    return overlay

def main():
    parser = argparse.ArgumentParser(description="MoveNet Pose Detection on Images")
    parser.add_argument('--model', type=str, default='lightning', choices=['lightning', 'thunder'],
                        help="Model variant: lightning (fast) or thunder (accurate)")
    parser.add_argument('--image_dir', type=str, default='./images', help="Input images folder")
    parser.add_argument('--output_dir', type=str, default='./output', help="Output folder")
    parser.add_argument('--threshold', type=float, default=0.3, help="Confidence threshold for keypoints")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading MoveNet {args.model.upper()}...")
    movenet, input_size = load_movenet(args.model)
    print(f"Model loaded. Input size: {input_size}x{input_size}")

    image_files = [f for f in os.listdir(args.image_dir)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    if not image_files:
        print("No images found in ./images/. Add some JPG/PNG files and try again.")
        return

    for filename in image_files:
        image_path = os.path.join(args.image_dir, filename)
        image_bgr = cv2.imread(image_path)
        if image_bgr is None:
            print(f"Failed to load {filename}")
            continue

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        keypoints = run_inference(movenet, image_rgb, input_size)

        result_image = draw_keypoints_and_skeleton(image_bgr, keypoints, args.threshold)

        output_path = os.path.join(args.output_dir, f"pose_{filename}")
        cv2.imwrite(output_path, result_image)

        print(f"\n{filename}:")
        for i, (y, x, score) in enumerate(keypoints):
            if score > args.threshold:
                print(f"  {KEYPOINT_NAMES[i]:12}: ({x:6.1f}, {y:6.1f})  confidence: {score:.3f}")

    print(f"\nAll done! Annotated images saved to ./{args.output_dir}")

if __name__ == "__main__":
    main()