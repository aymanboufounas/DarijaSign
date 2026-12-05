"""Optional comparison requiring the separately installed MediaPipe 0.10.21."""
import cv2
import numpy as np


class LandmarkComparison:
    def __init__(self):
        import mediapipe as mp

        self.hands = mp.solutions.hands.Hands(max_num_hands=2)
        self.pose = mp.solutions.pose.Pose()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.hands.close()
        self.pose.close()

    def frame(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        hands = self.hands.process(rgb)
        pose = self.pose.process(rgb)
        return {"hands": [{"handedness": label.classification[0].label,
                           "xyz": np.array([[p.x, p.y, p.z] for p in hand.landmark]).tolist()}
                          for hand, label in zip(hands.multi_hand_landmarks or [], hands.multi_handedness or [])],
                "pose": [[p.x, p.y, p.z, p.visibility] for p in pose.pose_landmarks.landmark]
                if pose.pose_landmarks else []}
