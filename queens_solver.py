import cv2
import numpy as np
import time
from PIL import Image, ImageGrab, ImageDraw, ImageFont
import hashlib

COLOR_THRESHOLD = 25
POLL_SECONDS = 0.5
SHOW_STEPS = False  # True = show process images, False = show only final solution


def get_line_positions(score, threshold=0.5):
    positions = np.where(score > threshold)[0]

    if len(positions) == 0:
        return []

    lines = []
    group = [positions[0]]

    for p in positions[1:]:
        if p == group[-1] + 1:
            group.append(p)
        else:
            lines.append(int(np.mean(group)))
            group = [p]

    lines.append(int(np.mean(group)))
    return lines


def color_distance(c1, c2):
    return np.linalg.norm(np.array(c1) - np.array(c2))


def solve_queens_regions(board):
    n = len(board)

    used_cols = set()
    used_regions = set()
    queens = []

    def is_touching(r1, c1, r2, c2):
        return abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1

    def is_valid(row, col):
        region = board[row][col]

        if col in used_cols:
            return False

        if region in used_regions:
            return False

        for qr, qc in queens:
            if is_touching(row, col, qr, qc):
                return False

        return True

    def backtrack(row):
        if row == n:
            return True

        for col in range(n):
            if is_valid(row, col):
                queens.append((row, col))
                used_cols.add(col)
                used_regions.add(board[row][col])

                if backtrack(row + 1):
                    return True

                queens.pop()
                used_cols.remove(col)
                used_regions.remove(board[row][col])

        return False

    if backtrack(0):
        return queens

    return None


def image_to_board_array_and_lines(pil_image, color_threshold=25):
    rgb = np.array(pil_image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    black_mask = gray < 60

    vertical_score = black_mask.mean(axis=0)
    horizontal_score = black_mask.mean(axis=1)

    x_lines = get_line_positions(vertical_score)
    y_lines = get_line_positions(horizontal_score)

    rows = len(y_lines) - 1
    cols = len(x_lines) - 1

    if rows < 4 or cols < 4 or rows != cols:
        raise ValueError(f"Invalid grid detected: {rows} x {cols}")

    cell_colors = []

    for r in range(rows):
        row_colors = []

        for c in range(cols):
            x1, x2 = x_lines[c], x_lines[c + 1]
            y1, y2 = y_lines[r], y_lines[r + 1]

            dx = (x2 - x1) // 4
            dy = (y2 - y1) // 4

            sample = rgb[y1 + dy:y2 - dy, x1 + dx:x2 - dx]
            avg_color = sample.reshape(-1, 3).mean(axis=0)

            row_colors.append(avg_color)

        cell_colors.append(row_colors)

    groups = []
    board_array = []

    for r in range(rows):
        row = []

        for c in range(cols):
            color = cell_colors[r][c]

            group_id = None

            for i, group_color in enumerate(groups):
                if color_distance(color, group_color) < color_threshold:
                    group_id = i + 1
                    break

            if group_id is None:
                groups.append(color)
                group_id = len(groups)

            row.append(group_id)

        board_array.append(row)

    return rgb, gray, black_mask, board_array, x_lines, y_lines


def draw_solution(rgb, solution, x_lines, y_lines):
    output = rgb.copy()

    for r, c in solution:
        x1, x2 = x_lines[c], x_lines[c + 1]
        y1, y2 = y_lines[r], y_lines[r + 1]

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        radius = min(x2 - x1, y2 - y1) // 4

        cv2.circle(output, (cx, cy), radius, (255, 0, 0), -1)
        cv2.circle(output, (cx, cy), radius, (0, 0, 0), 2)

        cv2.putText(
            output,
            "Q",
            (cx - radius // 2, cy + radius // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            3
        )

    return output


def draw_detected_grid(rgb, x_lines, y_lines):
    output = rgb.copy()

    for x in x_lines:
        cv2.line(output, (x, 0), (x, output.shape[0]), (255, 0, 0), 2)

    for y in y_lines:
        cv2.line(output, (0, y), (output.shape[1], y), (255, 0, 0), 2)

    return output


def draw_sample_areas(rgb, x_lines, y_lines):
    output = rgb.copy()
    rows = len(y_lines) - 1
    cols = len(x_lines) - 1

    for r in range(rows):
        for c in range(cols):
            x1, x2 = x_lines[c], x_lines[c + 1]
            y1, y2 = y_lines[r], y_lines[r + 1]

            dx = (x2 - x1) // 4
            dy = (y2 - y1) // 4

            sx1, sx2 = x1 + dx, x2 - dx
            sy1, sy2 = y1 + dy, y2 - dy

            cv2.rectangle(output, (sx1, sy1), (sx2, sy2), (255, 255, 255), 2)

    return output


def draw_board_array_image(board_array, cell_size=60):
    """Render the 2D integer board as a plain white grid with black numbers."""
    n = len(board_array)
    padding = 10
    font_scale = 0.7
    font_thickness = 1
    font = cv2.FONT_HERSHEY_SIMPLEX

    img_h = n * cell_size + padding * 2
    img_w = n * cell_size + padding * 2

    canvas = np.ones((img_h, img_w, 3), dtype=np.uint8) * 255

    for r in range(n):
        for c in range(n):
            val = board_array[r][c]

            x1 = padding + c * cell_size
            y1 = padding + r * cell_size
            x2 = x1 + cell_size
            y2 = y1 + cell_size

            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 0), 1)

            label = str(val)
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thickness)
            tx = x1 + (cell_size - tw) // 2
            ty = y1 + (cell_size + th) // 2

            cv2.putText(canvas, label, (tx, ty), font, font_scale, (0, 0, 0), font_thickness)

    return canvas


def draw_combined(rgb, gray, board_array, x_lines, y_lines, solution):
    """
    Combine 6 panels into a 2-column x 3-row grid:

      [1. Original]     [2. Grayscale]
      [3. Grid lines]   [4. Sample areas]
      [5. 2D array]     [6. Solution]

    Each panel has a title drawn at the top.
    """
    grid_img   = draw_detected_grid(rgb, x_lines, y_lines)
    sample_img = draw_sample_areas(rgb, x_lines, y_lines)
    solved_img = draw_solution(rgb, solution, x_lines, y_lines)
    array_img  = draw_board_array_image(board_array)

    def to_rgb3(img):
        if img.ndim == 2:
            return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_GRAY2RGB)
        if img.dtype == bool:
            return cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
        return img.copy()

    THUMB_W = 400
    THUMB_H = 300
    TITLE_H = 32
    COLS = 3
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.65
    FONT_THICKNESS = 1

    panels_raw = [
        ("1. Original",     to_rgb3(rgb)),
        ("2. Grayscale",    to_rgb3(gray)),
        ("3. Grid lines",   to_rgb3(grid_img)),
        ("4. Sample areas", to_rgb3(sample_img)),
        ("5. 2D array",     to_rgb3(array_img)),
        ("6. Solution",     to_rgb3(solved_img)),
    ]

    panels = []
    for title, img in panels_raw:
        h, w = img.shape[:2]
        scale = min(THUMB_W / w, THUMB_H / h)
        nw, nh = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

        canvas = np.full((THUMB_H, THUMB_W, 3), 240, dtype=np.uint8)
        y_off = (THUMB_H - nh) // 2
        x_off = (THUMB_W - nw) // 2
        canvas[y_off:y_off+nh, x_off:x_off+nw] = resized

        title_bar = np.full((TITLE_H, THUMB_W, 3), 40, dtype=np.uint8)
        (tw, th), _ = cv2.getTextSize(title, FONT, FONT_SCALE, FONT_THICKNESS)
        tx = (THUMB_W - tw) // 2
        ty = (TITLE_H + th) // 2
        cv2.putText(title_bar, title, (tx, ty), FONT, FONT_SCALE, (220, 220, 220), FONT_THICKNESS)

        panel = np.vstack([title_bar, canvas])
        panels.append(panel)

    rows = []
    for i in range(0, len(panels), COLS):
        row = np.hstack(panels[i:i+COLS])
        rows.append(row)

    combined = np.vstack(rows)
    return combined


def show_process_images(rgb, gray, board_array, x_lines, y_lines, solution):
    combined = draw_combined(rgb, gray, board_array, x_lines, y_lines, solution)
    Image.fromarray(combined).show(title="Queens Solver — all steps")


def get_clipboard_image():
    data = ImageGrab.grabclipboard()

    if data is None:
        return None

    if isinstance(data, list):
        return None

    return data


def image_hash(pil_image):
    small = pil_image.convert("RGB").resize((64, 64))
    return hashlib.md5(small.tobytes()).hexdigest()


def watch_clipboard():
    print("Watching clipboard...")
    print("Use Win + Shift + S to screenshot the Queens board.")
    print("Press Ctrl+C to stop.\n")

    last_hash = None

    while True:
        try:
            img = get_clipboard_image()

            if img is None:
                time.sleep(POLL_SECONDS)
                continue

            current_hash = image_hash(img)

            if current_hash == last_hash:
                time.sleep(POLL_SECONDS)
                continue

            last_hash = current_hash

            rgb, gray, black_mask, board_array, x_lines, y_lines = image_to_board_array_and_lines(
                img,
                color_threshold=COLOR_THRESHOLD
            )

            solution = solve_queens_regions(board_array)

            if solution is None:
                print("No solution found.\n")
                continue

            one_based = [(r + 1, c + 1) for r, c in solution]

            print("Solution:")
            print(one_based)
            print()

            if SHOW_STEPS:
                show_process_images(
                    rgb,
                    gray,
                    board_array,
                    x_lines,
                    y_lines,
                    solution
                )
            else:
                solved_img = draw_solution(
                    rgb,
                    solution,
                    x_lines,
                    y_lines
                )

                Image.fromarray(solved_img).show(title="Queens Solution")

        except KeyboardInterrupt:
            print("\nStopped.")
            break

        except Exception as e:
            print(f"Skipped clipboard image: {e}\n")

        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    watch_clipboard()