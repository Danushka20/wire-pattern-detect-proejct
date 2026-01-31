import cv2

class VideoCamera:
    def __init__(self):
        # Open default camera. Change to 1 or 2 if multiple cameras exist.
        self.video = cv2.VideoCapture(0)
        
        # Set resolution to reasonable standard
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    def __del__(self):
        self.video.release()

    def get_frame(self):
        success, image = self.video.read()
        if not success:
            return None
        return image
