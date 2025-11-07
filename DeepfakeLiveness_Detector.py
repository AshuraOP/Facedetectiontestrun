# Save this as DeepfakeLiveness_Detector.py
# This script REQUIRES the 'FaceTrackingModule.py' file to be in the same directory.

import cv2
import time
import math
import numpy as np
import FaceTrackingModule as ftm  # Import the module we already created

# --- Configuration ---
# Thresholds - YOU WILL NEED TO TUNE THESE
BLINK_EAR_THRESHOLD = 25  # Eye Aspect Ratio threshold for blink
JITTER_THRESHOLD = 0.8  # Max allowed distance change (jitter) per frame
# A high value means high jitter is detected.

# --- Landmark Definitions (from MediaPipe) ---
# Eye landmarks
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_EYE_LEFT_CORNER = 133
LEFT_EYE_RIGHT_CORNER = 33

# "Stable" landmarks for jitter detection (should be on rigid parts of the face)
# We'll use the left and right eye inner corners.
STABLE_POINT_1 = 133  # Left eye corner
STABLE_POINT_2 = 362  # Right eye corner


# --- Main Program ---
def main():
    cap = cv2.VideoCapture(0)
    wCam, hCam = 640, 480
    cap.set(3, wCam)
    cap.set(4, hCam)

    pTime = 0
    detector = ftm.faceMeshDetector(maxFaces=1)

    # Variables for liveness checks
    prev_stable_distance = 0
    isBlinking = False

    print("Starting Liveness Detector... Press 'q' to quit.")

    while True:
        success, img = cap.read()
        if not success:
            break

        # Flip image for a natural view
        img = cv2.flip(img, 1)

        # Find face and landmarks
        img = detector.findFaceMesh(img, draw=True)  # Draw the mesh for visualization
        lmList, bbox = detector.findPosition(img, draw=False)

        # Default Liveness Status
        blink_status = "Blink: NO"
        jitter_status = "Jitter: OK"
        overall_status = "REAL"
        status_color = (0, 255, 0)  # Green

        if len(lmList) != 0:

            # --- 1. Blink Detection (EAR) ---
            # Calculate vertical eye distance
            lengthV, img, _ = detector.findDistance(LEFT_EYE_TOP, LEFT_EYE_BOTTOM, img, draw=False)
            # Calculate horizontal eye distance
            lengthH, img, _ = detector.findDistance(LEFT_EYE_LEFT_CORNER, LEFT_EYE_RIGHT_CORNER, img, draw=False)

            # Calculate Eye Aspect Ratio (EAR)
            ear = (lengthV / (lengthH + 1e-6)) * 100  # *100 for easier thresholding

            if ear < BLINK_EAR_THRESHOLD:
                blink_status = "Blink: YES"
                isBlinking = True
            else:
                isBlinking = False

            # --- 2. Landmark Jitter Detection ---
            # Calculate distance between the two stable points
            stable_dist, img, _ = detector.findDistance(STABLE_POINT_1, STABLE_POINT_2, img, draw=False)

            if prev_stable_distance > 0:
                # Calculate the change (jitter) since the last frame
                jitter_score = abs(stable_dist - prev_stable_distance)

                jitter_status = f"Jitter: {jitter_score:.2f}"

                # If jitter is too high, flag it
                if jitter_score > JITTER_THRESHOLD:
                    jitter_status = f"Jitter: {jitter_score:.2f} (HIGH!)"
                    overall_status = "SUSPICIOUS"
                    status_color = (0, 0, 255)  # Red

            # Store current distance for the next frame
            prev_stable_distance = stable_dist

            # --- 3. Display Results ---
            cv2.putText(img, f"EAR: {ear:.2f}", (bbox[0], bbox[1] - 80),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
            cv2.putText(img, blink_status, (bbox[0], bbox[1] - 50),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)
            cv2.putText(img, jitter_status, (bbox[0], bbox[1] - 20),
                        cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 2)

        else:
            # No face detected
            prev_stable_distance = 0  # Reset jitter
            overall_status = "NO FACE"
            status_color = (0, 255, 255)  # Yellow

        # Display overall status
        cv2.putText(img, overall_status, (10, 110),
                    cv2.FONT_HERSHEY_PLAIN, 3, status_color, 3)

        # Display FPS
        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime
        cv2.putText(img, f'FPS: {int(fps)}', (10, 70),
                    cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

        cv2.imshow("Deepfake Liveness Detector", img)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()