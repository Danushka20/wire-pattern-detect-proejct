import cv2
import os
import argparse
from detector import WireAnalysis

def main():
    parser = argparse.ArgumentParser(description="Industrial Wire Detection System")
    parser.add_argument("--input", type=str, help="Path to an image or directory")
    parser.add_argument("--count", type=int, default=4, help="Expected wire count")
    args = parser.parse_args()

    detector = WireAnalysis(target_wire_count=args.count)

    if not args.input:
        print("Please provide an input image or directory using --input")
        return

    if os.path.isfile(args.input):
        process_single_image(args.input, detector)
    elif os.path.isdir(args.input):
        for filename in os.listdir(args.input):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                process_single_image(os.path.join(args.input, filename), detector)
    else:
        print(f"Error: {args.input} is not a valid file or directory")

def process_single_image(image_path, detector):
    image = cv2.imread(image_path)
    if image is None:
        print(f"Could not read image: {image_path}")
        return

    result, output_img = detector.analyze(image)
    print(f"File: {os.path.basename(image_path)} | Result: {result}")

    # Save output for verification
    output_dir = "output"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_path = os.path.join(output_dir, os.path.basename(image_path))
    cv2.imwrite(output_path, output_img)

if __name__ == "__main__":
    main()
