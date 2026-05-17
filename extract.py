import cv2
import numpy as np
import pandas as pd
import os

# --- SCRIPT CONFIGURATION ---

# Set to True to save images of each step for debugging purposes
# A folder named 'debug' will be created.
DEBUG_MODE = True

BASE_DIR = os.getcwd()
IMAGES_DIR = os.path.join(BASE_DIR, "images")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
DEBUG_DIR = os.path.join(BASE_DIR, "debug")

SCORE_MAP = {
    0: "+++", 1: "++", 2: "+", 3: "+/-", 4: "-", 5: "--", 6: "---"
}

# --- CONFIGS (NOW SIMPLIFIED) ---
# We no longer need source_points or start coordinates.
# The number of questions and cell dimensions are still needed to create
# the final flat, warped image.
FRONT_PAGE_CONFIG = {
    "start_id": 1,
    "num_questions": 28,
    "cell_width": 90,  # Average width
    "cell_height": 40,  # Average height
    "padding": 0,
    "threshold": 0.15,
    "border": 3
}

BACK_PAGE_CONFIG = {
    "start_id": 28,
    "num_questions": 29,
    "cell_width": 90,
    "cell_height": 40,
    "padding": 0.4,
    "threshold": 0.15,
    "border": 5
}


# --- HELPER FUNCTION TO ORDER CORNER POINTS ---
def order_points(pts):
    """
    Sorts the four corner points in top-left, top-right,
    bottom-right, bottom-left order.
    """
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left has the smallest sum
    rect[2] = pts[np.argmax(s)]  # Bottom-right has the largest sum

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right has the smallest difference
    rect[3] = pts[np.argmax(diff)]  # Bottom-left has the largest difference

    return rect


# --- NEW FUNCTION TO AUTOMATICALLY FIND THE GRID ---
def find_grid_corners(image, image_filename_for_debug=""):    
    """
    Finds the largest 4-sided contour in the image, which is assumed
    to be the answer grid. Returns the 4 corner points.
    """

    global DEBUG_MODE

    # Pre-processing
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)
    expanded = cv2.dilate(edged, None, iterations=2)

    if DEBUG_MODE:
        debug_path = os.path.join(DEBUG_DIR, f"{image_filename_for_debug}_1_edged.jpg")
        cv2.imwrite(debug_path, edged)
        debug_path = os.path.join(DEBUG_DIR, f"{image_filename_for_debug}_2_expanded.jpg")
        cv2.imwrite(debug_path, expanded)

    # Find contours
    contours, _ = cv2.findContours(
        expanded.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    if DEBUG_MODE:
        debug_img_contours = image.copy()
        cv2.drawContours(debug_img_contours, contours, -1, (0, 255, 0), 1)
        debug_path = os.path.join(DEBUG_DIR, f"{image_filename_for_debug}_3_contours.jpg")
        cv2.imwrite(debug_path, debug_img_contours)

    # Sort contours by area, descending
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    # Loop over sorted contours to find the first one with 4 points
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        if len(approx) == 4:
            if DEBUG_MODE:
                debug_img_contour = image.copy()
                cv2.drawContours(debug_img_contour, [approx], -1, (0, 255, 0), 3)
                debug_path = os.path.join(DEBUG_DIR, f"{image_filename_for_debug}_4_contour.jpg")
                cv2.imwrite(debug_path, debug_img_contour)
            # We found our grid, return the corners
            return approx.reshape(4, 2)

    return None  # Return None if no 4-sided contour is found


# --- CORE PROCESSING FUNCTION (UPDATED) ---
def extract_data_from_image(image_path, config, filename):
    global DEBUG_MODE

    image = cv2.imread(image_path)
    if image is None:
        print(f"  -> Warning: Could not load image {image_path}. Skipping.")
        return []

    # 1. AUTOMATICALLY FIND GRID CORNERS
    corners = find_grid_corners(image, filename)

    if corners is None:
        print(f"  -> ERROR: Could not find the grid in {filename}. Skipping.")
        return []

    # Order the points for a consistent transform
    ordered_corners = order_points(corners)

    # 2. PERSPECTIVE TRANSFORM (same as before, but with auto-detected corners)
    num_choices = len(SCORE_MAP)
    dest_width = config["cell_width"] * num_choices
    dest_height = config["cell_height"] * config["num_questions"]

    dst_points = np.array([
        [0, 0], [dest_width - 1, 0],
        [dest_width - 1, dest_height - 1], [0, dest_height - 1]], dtype="float32")

    matrix = cv2.getPerspectiveTransform(
        ordered_corners.astype("float32"), dst_points)
    warped_image = cv2.warpPerspective(
        image, matrix, (dest_width, dest_height))

    if DEBUG_MODE:
        debug_path = os.path.join(DEBUG_DIR, f"{filename}_5_warped.jpg")
        cv2.imwrite(debug_path, warped_image)

    # 3. PROCESS THE WARPED IMAGE (same as before)
    gray = cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY)
    binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]

    # print("Dimensões", binary.shape)
    cell_w = int(binary.shape[1] / 8)
    cell_h = int(binary.shape[0] / (28 if config == FRONT_PAGE_CONFIG else 31))
    # print(f"  -> Detected cell dimensions: {cell_w}x{cell_h} pixels")

    extracted_data = []

    start_line = 1 if config == FRONT_PAGE_CONFIG else 0

    cells_image = warped_image.copy()

    for i in range(start_line, config["num_questions"]):
        max_mark_percentage = 0
        max_choice_index = -1

        for j in range(1, num_choices+1):
            x1 = (j * cell_w)
            y1 = (i * cell_h) + int(config["padding"] * (i - 1))

            x_center = x1 + int(cell_w / 2)
            y_center = y1 + int(cell_h / 2)

            px1 = x1 + int(config["border"])
            py1 = y1 + int(config["border"])
            px2 = x1 + cell_w - int(config["border"])
            py2 = y1 + cell_h - int(config["border"])

            px1 = x_center - int(cell_w / 4)
            py1 = y_center - int(cell_h / 4)
            px2 = x_center + int(cell_w / 4)
            py2 = y_center + int(cell_h / 4)

            cell_roi = binary[py1:py2, px1:px2]

            if cell_roi.size == 0:
                continue

            # write each rectangle to cells_image for debugging
            if DEBUG_MODE:
                cv2.rectangle(cells_image, (px1, py1),
                              (px2, py2), (0, 0, 255), 1)
                # cv2.imshow("Cell ROI", cell_roi)
                # cv2.waitKey(10)

            mark_percentage = cv2.countNonZero(cell_roi) / cell_roi.size

            if DEBUG_MODE:
                print(f"  -> Question {i + 1}, Choice {j}: Mark Percentage = {mark_percentage:.2%}")
                cv2.imwrite(os.path.join(DEBUG_DIR, f"{filename}_cell_{i+1}_{j}.jpg"), cell_roi)

            if mark_percentage > max_mark_percentage:
                max_mark_percentage = mark_percentage
                max_choice_index = j

        if max_choice_index != -1:
            question_id = config["start_id"] + i - start_line
            score = SCORE_MAP.get(max_choice_index - 1, "UNKNOWN")
            extracted_data.append({"id": question_id, "nota": score})

    if DEBUG_MODE:
        debug_cells_path = os.path.join(DEBUG_DIR, f"{filename}_cells.jpg")
        cv2.imwrite(debug_cells_path, cells_image)
    return extracted_data


# --- MAIN EXECUTION LOGIC ---
if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if DEBUG_MODE:
        os.makedirs(DEBUG_DIR, exist_ok=True)

    if not os.path.exists(IMAGES_DIR):
        print(f"Error: The '{IMAGES_DIR}' directory was not found.")
    else:
        print("Starting answer sheet processing...")
        student_folders = sorted([f for f in os.listdir(
            IMAGES_DIR) if os.path.isdir(os.path.join(IMAGES_DIR, f))])
        
        for folder_name in student_folders:
            print(f"\nProcessing student folder: {folder_name}")
            student_folder_path = os.path.join(IMAGES_DIR, folder_name)

            front_path = os.path.join(student_folder_path, "frente.jpg")
            back_path = os.path.join(student_folder_path, "verso.jpg")

            student_results = []

            if os.path.exists(front_path):
                filename = f"{folder_name}_frente"
                front_data = extract_data_from_image(
                    front_path, FRONT_PAGE_CONFIG, filename)
                student_results.extend(front_data)
                print(
                    f"-> Processed 'frente.jpg': {len(front_data)} marks found.")

            if os.path.exists(back_path):
                filename = f"{folder_name}_verso"
                back_data = extract_data_from_image(
                    back_path, BACK_PAGE_CONFIG, filename)
                student_results.extend(back_data)
                print(
                    f"-> Processed 'verso.jpg': {len(back_data)} marks found.")

            if student_results:
                df = pd.DataFrame(student_results)
                df = df.sort_values(by="id").reset_index(drop=True)
                output_path = os.path.join(RESULTS_DIR, f"{folder_name}.csv")
                df.to_csv(output_path, index=False)
                print(f"-> Successfully saved results to '{output_path}'")
            else:
                print("-> No valid marks detected for this student.")

        print("\nProcessing complete.")
