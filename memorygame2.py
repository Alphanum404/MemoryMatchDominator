# =====================================================================
# == PAIR-SCANNING MEMORY_GRID_SOLVER v5.7 - Enhanced Image Matching ==
# =====================================================================

import pyautogui
import time
import cv2
import numpy as np
from PIL import Image
import os

# --- OPTIMIZED CONFIGURATION ---
GRID_ROWS = 5
GRID_COLS = 4
TOTAL_CARDS = GRID_ROWS * GRID_COLS
CARD_SCAN_REGION_SIZE = (80, 80)
CLICK_PAUSE = 0.05
CARD_FLIP_ANIMATION = 0.4
POST_SCAN_DELAY = 1.0
DEBUG_SAVE_IMAGES = True
SIMILARITY_THRESHOLD = 0.75  # Lowered threshold for better matching

# --- GLOBAL STATE ---
card_centers = []
pyautogui.FAILSAFE = True

def simple_visual_hash(image: Image.Image) -> str:
    gray = image.convert('L')
    resized = gray.resize((8, 8), Image.Resampling.LANCZOS)
    arr = np.array(resized)
    avg = arr.mean()
    return ''.join(['1' if bit > avg else '0' for bit in arr.flatten()])

def save_debug_image(image, filename):
    if DEBUG_SAVE_IMAGES:
        if not os.path.exists("debug_cards"):
            os.makedirs("debug_cards")
        image.save(f"debug_cards/{filename}")

def capture_region(card_index):
    cx, cy = card_centers[card_index]
    scan_x = cx - CARD_SCAN_REGION_SIZE[0] // 2
    scan_y = cy - CARD_SCAN_REGION_SIZE[1] // 2
    region = (scan_x, scan_y, CARD_SCAN_REGION_SIZE[0], CARD_SCAN_REGION_SIZE[1])
    return pyautogui.screenshot(region=region)

def calculate_visual_similarity(img1: Image.Image, img2: Image.Image) -> float:
    """
    Enhanced similarity calculation using multiple methods for better accuracy.
    """
    # Convert to numpy arrays
    arr1 = np.array(img1.convert('RGB'))
    arr2 = np.array(img2.convert('RGB'))
    
    # Method 1: Structural Similarity (SSIM) - works well for similar structures
    gray1 = cv2.cvtColor(arr1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(arr2, cv2.COLOR_RGB2GRAY)
    
    # Calculate SSIM
    from skimage.metrics import structural_similarity
    try:
        ssim_score = structural_similarity(gray1, gray2)
    except ImportError:
        # Fallback if skimage not available
        ssim_score = 0.0
    
    # Method 2: Histogram Comparison
    hist1 = cv2.calcHist([arr1], [0, 1, 2], None, [50, 50, 50], [0, 256, 0, 256, 0, 256])
    hist2 = cv2.calcHist([arr2], [0, 1, 2], None, [50, 50, 50], [0, 256, 0, 256, 0, 256])
    hist_score = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    
    # Method 3: Feature-based comparison using ORB
    orb = cv2.ORB_create(nfeatures=100)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)
    
    feature_score = 0.0
    if des1 is not None and des2 is not None and len(des1) > 0 and len(des2) > 0:
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        if len(matches) > 0:
            # Calculate match quality
            good_matches = [m for m in matches if m.distance < 50]
            feature_score = len(good_matches) / max(len(kp1), len(kp2), 1)
    
    # Method 4: Direct pixel comparison (MSE-based)
    mse = np.mean((arr1.astype(float) - arr2.astype(float)) ** 2)
    max_mse = 255.0 ** 2
    mse_score = 1.0 - (mse / max_mse)
    
    # Method 5: Template matching (original method, improved)
    template_score = cv2.matchTemplate(gray1, gray2, cv2.TM_CCOEFF_NORMED)[0][0]
    template_score = max(0, template_score)  # Ensure non-negative
    
    # Combine all methods with weights
    weights = {
        'ssim': 0.3,
        'hist': 0.25,
        'feature': 0.2,
        'mse': 0.15,
        'template': 0.1
    }
    
    combined_score = (
        weights['ssim'] * ssim_score +
        weights['hist'] * hist_score +
        weights['feature'] * feature_score +
        weights['mse'] * mse_score +
        weights['template'] * template_score
    )
    
    return combined_score

def calculate_visual_similarity_simple(img1: Image.Image, img2: Image.Image) -> float:
    """
    Simplified fallback similarity calculation if advanced methods fail.
    """
    # Convert to grayscale
    gray1 = np.array(img1.convert('L'))
    gray2 = np.array(img2.convert('L'))
    
    # Method 1: Normalized Cross Correlation
    correlation = cv2.matchTemplate(gray1, gray2, cv2.TM_CCORR_NORMED)[0][0]
    
    # Method 2: Histogram comparison
    hist1 = cv2.calcHist([gray1], [0], None, [256], [0, 256])
    hist2 = cv2.calcHist([gray2], [0], None, [256], [0, 256])
    hist_corr = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    
    # Method 3: Mean Squared Error similarity
    mse = np.mean((gray1.astype(float) - gray2.astype(float)) ** 2)
    mse_similarity = 1.0 / (1.0 + mse / 10000.0)  # Normalize MSE
    
    # Combine the three methods
    combined = (correlation * 0.5 + hist_corr * 0.3 + mse_similarity * 0.2)
    return max(0, min(1, combined))

def analyze_all_pairs_and_find_matches(card_data):
    """
    Comprehensive analysis to find the best matches for all cards.
    """
    print("\n🔍 Performing comprehensive pair analysis...")
    
    # Create similarity matrix
    card_indices = list(card_data.keys())
    n_cards = len(card_indices)
    similarity_matrix = np.zeros((n_cards, n_cards))
    
    print("📊 Computing similarity matrix...")
    for i, idx1 in enumerate(card_indices):
        for j, idx2 in enumerate(card_indices):
            if i != j:
                img1 = card_data[idx1][0]
                img2 = card_data[idx2][0]
                try:
                    similarity = calculate_visual_similarity(img1, img2)
                except:
                    # Fallback to simple method if advanced fails
                    similarity = calculate_visual_similarity_simple(img1, img2)
                similarity_matrix[i][j] = similarity
    
    # Find best pairs
    pairs = []
    used_indices = set()
    
    print("\n🎯 Finding optimal pairs...")
    
    # Sort all possible pairs by similarity score
    pair_candidates = []
    for i in range(n_cards):
        for j in range(i + 1, n_cards):
            score = similarity_matrix[i][j]
            pair_candidates.append((score, card_indices[i], card_indices[j]))
    
    # Sort by score (highest first)
    pair_candidates.sort(reverse=True, key=lambda x: x[0])
    
    # Select non-overlapping pairs
    for score, idx1, idx2 in pair_candidates:
        if idx1 not in used_indices and idx2 not in used_indices:
            if score >= SIMILARITY_THRESHOLD:
                pairs.append([idx1, idx2])
                used_indices.add(idx1)
                used_indices.add(idx2)
                print(f"  ✅ Pair found: Card {idx1 + 1} & Card {idx2 + 1} (Similarity: {score:.2%})")
            else:
                break  # Stop if similarity is too low
    
    # Check for unpaired cards
    unpaired = [idx for idx in card_indices if idx not in used_indices]
    if unpaired:
        print(f"\n⚠️ Warning: {len(unpaired)} cards remain unpaired: {[i+1 for i in unpaired]}")
        
        # Try to pair remaining cards with lower threshold
        lower_threshold = SIMILARITY_THRESHOLD * 0.7
        print(f"🔍 Attempting to pair remaining cards with lower threshold ({lower_threshold:.0%})...")
        
        for score, idx1, idx2 in pair_candidates:
            if idx1 in unpaired and idx2 in unpaired and score >= lower_threshold:
                pairs.append([idx1, idx2])
                unpaired.remove(idx1)
                unpaired.remove(idx2)
                print(f"  ⚡ Emergency pair: Card {idx1 + 1} & Card {idx2 + 1} (Similarity: {score:.2%})")
    
    return pairs

def scan_and_map_all_cards():
    print("\n=== PHASE 1: SCANNING & MAPPING ALL CARDS ===")
    
    if DEBUG_SAVE_IMAGES:
        if os.path.exists("debug_cards"):
            import shutil
            shutil.rmtree("debug_cards")
        os.makedirs("debug_cards")
        print("🐛 Debug mode: Images will be saved to 'debug_cards' folder")
        
    card_data = {}
    indices_to_scan = list(range(TOTAL_CARDS))
    
    # --- Part 1: Scanning ---
    i = 0
    while i < len(indices_to_scan) - 1:
        card1_idx, card2_idx = indices_to_scan[i], indices_to_scan[i+1]
        print(f"\n🔍 Revealing cards {card1_idx + 1} & {card2_idx + 1} to scan...")
        
        pyautogui.click(card_centers[card1_idx], duration=CLICK_PAUSE)
        time.sleep(CARD_FLIP_ANIMATION)
        pyautogui.click(card_centers[card2_idx], duration=CLICK_PAUSE)
        time.sleep(CARD_FLIP_ANIMATION)
        
        image1, image2 = capture_region(card1_idx), capture_region(card2_idx)
        save_debug_image(image1, f"card_{card1_idx+1:02d}_captured.png")
        save_debug_image(image2, f"card_{card2_idx+1:02d}_captured.png")
        
        card_data[card1_idx] = (image1, simple_visual_hash(image1))
        card_data[card2_idx] = (image2, simple_visual_hash(image2))
        
        time.sleep(POST_SCAN_DELAY)
        i += 2

    if len(indices_to_scan) % 2 != 0:
        last_card_idx = indices_to_scan[-1]
        print(f"\n🔍 Revealing final card {last_card_idx + 1} to scan...")
        pyautogui.click(card_centers[last_card_idx], duration=CLICK_PAUSE)
        time.sleep(CARD_FLIP_ANIMATION)
        image = capture_region(last_card_idx)
        save_debug_image(image, f"card_{last_card_idx+1:02d}_captured.png")
        card_data[last_card_idx] = (image, simple_visual_hash(image))
        time.sleep(POST_SCAN_DELAY)

    print("\n📊 SCANNING COMPLETE! All card images have been captured.")

    # --- Part 2: Enhanced Pair Finding ---
    pairs = analyze_all_pairs_and_find_matches(card_data)
    
    if len(pairs) == TOTAL_CARDS // 2:
        print(f"\n🎉 SUCCESS: All {len(pairs)} pairs identified!")
        solution = {}
        for i, pair in enumerate(pairs):
            solution[f"pair_{i}"] = sorted(pair)
        return solution
    else:
        print(f"\n⚠️ Partial success: Found {len(pairs)} pairs out of {TOTAL_CARDS // 2} expected.")
        if len(pairs) > 0:
            solution = {}
            for i, pair in enumerate(pairs):
                solution[f"pair_{i}"] = sorted(pair)
            return solution
        return None

def calibrate_grid():
    print("=== PAIR-SCANNING MEMORY GRID SOLVER v5.7 ===")
    input("\n[STEP 1] Position your mouse over the CENTER of the TOP-LEFT card and press Enter...")
    topLeft = pyautogui.position()
    print(f"Top-Left recorded: {topLeft}")
    input("\n[STEP 2] Position your mouse over the CENTER of the BOTTOM-RIGHT card and press Enter...")
    bottomRight = pyautogui.position()
    print(f"Bottom-Right recorded: {bottomRight}")
    return topLeft, bottomRight

def calculate_card_positions(topLeft, bottomRight):
    global card_centers
    card_centers.clear()
    grid_width = bottomRight.x - topLeft.x
    grid_height = bottomRight.y - topLeft.y
    card_width_step = grid_width / (GRID_COLS - 1) if GRID_COLS > 1 else 0
    card_height_step = grid_height / (GRID_ROWS - 1) if GRID_ROWS > 1 else 0

    for i in range(TOTAL_CARDS):
        row = i // GRID_COLS
        col = i % GRID_COLS
        x = topLeft.x + (col * card_width_step)
        y = topLeft.y + (row * card_height_step)
        card_centers.append((int(x), int(y)))
    print(f"\nGrid mapped: {GRID_ROWS}x{GRID_COLS} = {len(card_centers)} card positions calculated.")

def execute_known_solution(pair_data):
    print("\n=== PHASE 2: EXECUTING SOLUTION ===")
    pairs = list(pair_data.values())
    total_pairs = len(pairs)
    print(f"🎯 Ready to solve {total_pairs} identified pairs! Starting execution now...")

    for i, card_indices in enumerate(pairs):
        card1, card2 = card_indices
        print(f"\n🎮 Executing pair {i+1}/{total_pairs}: Clicking cards {card1+1} & {card2+1}")
        pyautogui.click(card_centers[card1], duration=CLICK_PAUSE)
        time.sleep(0.2)
        pyautogui.click(card_centers[card2], duration=CLICK_PAUSE)
        time.sleep(1.5)
        print(f"  ✅ Pair {i+1} executed!")
    print(f"\n🏆 ALL {total_pairs} PAIRS EXECUTED!")

def main():
    try:
        top_left, bottom_right = calibrate_grid()
        calculate_card_positions(top_left, bottom_right)
        
        print(f"\n⚙️ Settings: Capture Size = {CARD_SCAN_REGION_SIZE[0]}x{CARD_SCAN_REGION_SIZE[1]}, Similarity Threshold = {SIMILARITY_THRESHOLD:.0%}")
        
        input(f"\n🚀 Ready to scan {TOTAL_CARDS} cards. Press Enter to start...")
        
        start_time = time.time()
        solution_map = scan_and_map_all_cards()
        
        if solution_map:
            execute_known_solution(solution_map)
            end_time = time.time()
            duration = end_time - start_time
            print("\n" + "=" * 60)
            print("🏆 PUZZLE COMPLETED SUCCESSFULLY!")
            print(f"⏱️ Total time: {duration:.2f} seconds")
            print("=" * 60)
        else:
            print("\nCould not solve the puzzle. Check debug images in 'debug_cards' folder.")

    except KeyboardInterrupt:
        print("\n\n⏹️ Operation cancelled by user.")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
