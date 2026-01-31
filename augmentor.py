import cv2
import numpy as np
import random

class DataAugmentor:
    """
    Industrial Data Augmentation Pipeline.
    ensures masks (labels) transform exactly in sync with images.
    """
    def __init__(self):
        pass

    def rotate(self, image, mask, angle):
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # Image: Linear interpolation for quality, Border Replicate to fill gaps
        aug_img = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        
        # Mask: Nearest Neighbor to keep plain 0/255 values (no anti-aliasing gray pixels)
        aug_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        
        return aug_img, aug_mask

    def flip(self, image, mask, code):
        # code: 0=vertical, 1=horizontal
        aug_img = cv2.flip(image, code)
        aug_mask = cv2.flip(mask, code)
        return aug_img, aug_mask

    def noise(self, image):
        """Adds Gaussian noise to simulate camera sensor gain."""
        row, col, ch = image.shape
        mean = 0
        sigma = 15 # Noise level
        gauss = np.random.normal(mean, sigma, (row, col, ch))
        noisy = image + gauss
        return np.clip(noisy, 0, 255).astype(np.uint8)

    def brightness(self, image, factor):
        """Simulates different lighting conditions."""
        # factor > 1 brightens, < 1 darkens (Gamma correction style)
        table = np.array([((i / 255.0) ** (1/factor)) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)

    def blur(self, image):
        """Simulates out-of-focus camera."""
        k = random.choice([3, 5])
        return cv2.GaussianBlur(image, (k, k), 0)

    def generate_versions(self, image, mask, count=10):
        """
        Generates 'count' variations of the input image+mask pair.
        """
        generated = []
        for i in range(count):
            img_aug = image.copy()
            mask_aug = mask.copy()

            # --- Randomly apply Operations ---
            
            # 1. Rotation (-15 to 15 degrees) - Very common in wire movement
            if random.random() > 0.3:
                angle = random.randint(-15, 15)
                img_aug, mask_aug = self.rotate(img_aug, mask_aug, angle)

            # 2. Flip (Horizontal/Vertical)
            if random.random() > 0.5:
                code = random.randint(0, 1)
                img_aug, mask_aug = self.flip(img_aug, mask_aug, code)

            # 3. Brightness (Image only - mask stays same)
            if random.random() > 0.4:
                # Factor 0.7 (dark) to 1.3 (bright)
                factor = random.uniform(0.7, 1.3)
                img_aug = self.brightness(img_aug, factor)
                
            # 4. Blur (Image only)
            if random.random() > 0.7:
                img_aug = self.blur(img_aug)
            
            # 5. Sensor Noise (Image only)
            if random.random() > 0.7:
                img_aug = self.noise(img_aug)

            generated.append({
                "image": img_aug,
                "mask": mask_aug,
                "suffix": f"aug_{i}_{random.randint(1000,9999)}"
            })
            
        return generated
