import cv2
import numpy as np

class WireAnalysis:
    def __init__(self):
        # Configuration for structural detection
        self.kernel_size = 3
        # These can be auto-calibrated later
        self.struct_element = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    def _skeletonize(self, img):
        """
        Custom skeletonization using morphological erosion and subtraction.
        Replacement for skimage.morphology.skeletonize to avoid heavy dependencies.
        """
        img = img.copy()
        skel = np.zeros(img.shape, np.uint8)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        
        while True:
            open_img = cv2.morphologyEx(img, cv2.MORPH_OPEN, element)
            temp = cv2.subtract(img, open_img)
            eroded = cv2.erode(img, element)
            skel = cv2.bitwise_or(skel, temp)
            img = eroded.copy()
            if cv2.countNonZero(img) == 0:
                break
        return skel

    def analyze(self, image):
        """
        Main pipeline: Image -> Structural Analysis -> Mask & Skeleton
        Returns: (result_dict, debug_image)
        """
        # 1. Convert to Grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        # 2. Illumination Normalization (Divisive Normalization)
        # This helps eliminate shadows and lighting variations
        dilated = cv2.dilate(gray, np.ones((7,7), np.uint8))
        norm_gray = cv2.divide(gray, dilated, scale=255)
        
        # 3. TopHat Transformation
        # Highlights bright structures smaller than the structuring element
        # For wires, we want a kernel slightly larger than the wire width
        # Let's use a larger kernel to approximate wire width coverage
        tophat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        tophat = cv2.morphologyEx(norm_gray, cv2.MORPH_TOPHAT, tophat_kernel)

        # 4. Adaptive Thresholding
        # Using Otsu's binarization on the TopHat result is usually robust
        _, binary = cv2.threshold(tophat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 5. Clean up noise (Morphological Opening)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self.struct_element)
        
        # 5b. Advanced Noise Removal (Area Filter)
        # Only keep structures that have significant area (avoids random specks)
        contours_temp, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask = np.zeros_like(binary)
        for c in contours_temp:
            # Filter: Area > 100 pixels AND Aspect Ratio checks (optional)
            if cv2.contourArea(c) > 100:
                cv2.drawContours(clean_mask, [c], -1, 255, -1)
        binary = clean_mask
        
        # 6. Skeletonize
        skeleton = self._skeletonize(binary)

        # 7. Create Visualization (Green Overlay + Bounding Box)
        output_img = image.copy()
        
        # Draw skeleton in Red
        output_img[skeleton > 0] = [0, 0, 255]
        
        # Draw binary mask transparently (Green)
        mask_indices = np.where(binary > 0)
        output_img[mask_indices[0], mask_indices[1], 1] = 255  # Set Green channel to max

        # Draw Bounding Box (Blue) for better visibility
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            # Binary mask is already filtered by area, so we draw all remaining contours
            cv2.rectangle(output_img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(output_img, "Wire", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        return {
            "mask": binary,
            "skeleton": skeleton,
            "wire_pixels": cv2.countNonZero(binary)
        }, output_img

    def calibrate_from_bbox(self, image, bbox):
        """
        Future method for Step 5: Self-Training.
        Will extract statistics from the user-selected box.
        """
        x, y, w, h = bbox
        roi = image[y:y+h, x:x+w]
        # Analyze ROI to determine optimal parameters
        pass
