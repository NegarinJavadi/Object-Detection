from pathlib import Path
import cv2

IMAGE_PATH = Path("dataset/yolo-test/images/hard_hat_workers0.png")
LABEL_PATH = Path("dataset/yolo-test/labels/hard_hat_workers0.txt")
CLASS_NAMES = ["helmet", "head", "person"]

def main() -> None:
    image = cv2.imread(str(IMAGE_PATH))

    image_height, image_width = image.shape[:2]

    with LABEL_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            values = line.strip().split()

            if len(values) != 5:
                print(f"Skipping invalid label line: {line.strip()}")
                continue

            class_id = int(values[0])
            x_center = float(values[1])
            y_center = float(values[2])
            box_width = float(values[3])
            box_height = float(values[4])

            x_center *= image_width
            y_center *= image_height
            box_width *= image_width
            box_height *= image_height

            x1 = int(x_center - box_width / 2)
            y1 = int(y_center - box_height / 2)
            x2 = int(x_center + box_width / 2)
            y2 = int(y_center + box_height / 2)

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label_name = CLASS_NAMES[class_id]

            cv2.putText(image, label_name, (x1, max(y1 - 5, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.imshow("YOLO Label Verification", image)

    print("Press any key inside the image window to close.")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()