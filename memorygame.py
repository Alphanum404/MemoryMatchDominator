# =====================================================================
# == PAIR-SCANNING MEMORY_GRID_SOLVER v5.1 - Smart Pair Method    ==
# =====================================================================

import pyautogui
import time
import cv2
import numpy as np
from PIL import Image
from collections import defaultdict
import os

# --- OPTIMIZED CONFIGURATION ---
GRID_ROWS = 5
GRID_COLS = 4
TOTAL_CARDS = GRID_ROWS * GRID_COLS
CARD_SCAN_REGION_SIZE = (120, 120)  # Large capture area
CLICK_PAUSE = 0.1
CARD_FLIP_DELAY = 1.5  # Wait after clicking card for it to flip
PAIR_DELAY = 0.5  # Delay between capturing card 1 and card 2
MATCH_WAIT = 2.0  # Wait to see if cards match (stay flipped) or flip back
DEBUG_SAVE_IMAGES = True  # Save images for debugging

# --- GLOBAL STATE ---
card_centers = []
card_pairs = []  # Store found pairs
scanned_cards = set()  # Keep track of already scanned cards
pyautogui.FAILSAFE = True

def simple_visual_hash(image: Image.Image) -> str:
    """
    Simple but reliable visual hash
    """
    # Convert to grayscale
    gray = image.convert('L')
    
    # Resize to standard size
    resized = gray.resize((64, 64), Image.Resampling.LANCZOS)
    img_array = np.array(resized)
    
    # Create grid-based hash
    grid_size = 8
    cell_size = 64 // grid_size
    
    features = []
    for i in range(grid_size):
        for j in range(grid_size):
            y1 = i * cell_size
            y2 = (i + 1) * cell_size
            x1 = j * cell_size
            x2 = (j + 1) * cell_size
            
            cell = img_array[y1:y2, x1:x2]
            avg_intensity = np.mean(cell)
            quantized = int(avg_intensity // 16) * 16
            features.append(quantized)
    
    hash_str = ''.join([f"{f:03d}" for f in features])
    return hash_str

def save_debug_image(image, filename):
    """Save image for debugging"""
    if DEBUG_SAVE_IMAGES:
        if not os.path.exists("debug_cards"):
            os.makedirs("debug_cards")
        image.save(f"debug_cards/{filename}")

def capture_card_image(card_index):
    """
    Capture a single card's image after clicking
    """
    cx, cy = card_centers[card_index]
    scan_x = cx - CARD_SCAN_REGION_SIZE[0] // 2
    scan_y = cy - CARD_SCAN_REGION_SIZE[1] // 2
    region = (scan_x, scan_y, CARD_SCAN_REGION_SIZE[0], CARD_SCAN_REGION_SIZE[1])
    
    print(f"    📸 Capturing card {card_index + 1}...")
    
    # Click the card
    pyautogui.click(card_centers[card_index], duration=CLICK_PAUSE)
    
    # Wait for flip animation
    time.sleep(CARD_FLIP_DELAY)
    
    # Capture the image
    screenshot = pyautogui.screenshot(region=region)
    
    # Save for debugging
    if DEBUG_SAVE_IMAGES:
        save_debug_image(screenshot, f"card_{card_index+1:02d}_captured.png")
    
    return screenshot

def scan_card_pairs():
    """
    Scan cards in pairs and automatically find matches
    """
    print("\n=== PHASE 1: SMART PAIR SCANNING ===")
    print("Scanning cards in pairs - let the game show us matches!")
    
    if DEBUG_SAVE_IMAGES:
        # Clear debug folder
        if os.path.exists("debug_cards"):
            import shutil
            shutil.rmtree("debug_cards")
        os.makedirs("debug_cards")
        print("🐛 Debug mode: Images saved to 'debug_cards' folder")
    
    card_data = {}  # card_index -> (image, hash)
    found_pairs = []
    remaining_cards = list(range(TOTAL_CARDS))
    pair_number = 1
    
    while len(remaining_cards) >= 2:
        # Take first two unscanned cards
        card1 = remaining_cards[0]
        card2 = remaining_cards[1]
        
        print(f"\n🔍 Testing pair {pair_number}: Cards {card1+1} & {card2+1}")
        
        # Capture card 1
        print(f"  Clicking card {card1+1}...")
        image1 = capture_card_image(card1)
        hash1 = simple_visual_hash(image1)
        card_data[card1] = (image1, hash1)
        
        # Small delay before second card
        time.sleep(PAIR_DELAY)
        
        # Capture card 2
        print(f"  Clicking card {card2+1}...")
        image2 = capture_card_image(card2)
        hash2 = simple_visual_hash(image2)
        card_data[card2] = (image2, hash2)
        
        print(f"  Card {card1+1} hash: {hash1[:20]}...")
        print(f"  Card {card2+1} hash: {hash2[:20]}...")
        
        # Wait to see what happens
        print(f"  ⏳ Waiting {MATCH_WAIT}s to see if cards match...")
        time.sleep(MATCH_WAIT)
        
        # Check if hashes match
        if hash1 == hash2:
            print(f"  ✅ MATCH FOUND! Cards {card1+1} & {card2+1} are identical")
            found_pairs.append((card1, card2))
            remaining_cards.remove(card1)
            remaining_cards.remove(card2)
            print(f"  🎉 Pair {pair_number} solved automatically by game!")
        else:
            print(f"  ❌ Not a match - cards will flip back")
            # Cards should flip back automatically, just continue
            # Remove these cards from remaining and try different combinations
            remaining_cards.remove(card1)
            remaining_cards.remove(card2)
            
            # But we still need to find their actual matches later
            # Add them back to a "need_matching" list
            if not hasattr(scan_card_pairs, 'unmatched_cards'):
                scan_card_pairs.unmatched_cards = []
            scan_card_pairs.unmatched_cards.extend([card1, card2])
        
        pair_number += 1
        
        # Small break between pair attempts
        time.sleep(0.5)
    
    # Now try to match any remaining unmatched cards
    if hasattr(scan_card_pairs, 'unmatched_cards') and scan_card_pairs.unmatched_cards:
        print(f"\n🔄 Finding matches for {len(scan_card_pairs.unmatched_cards)} unmatched cards...")
        
        unmatched = scan_card_pairs.unmatched_cards.copy()
        
        # Try to find matches among unmatched cards
        while len(unmatched) >= 2:
            card1 = unmatched[0]
            best_match = None
            best_similarity = 0
            
            # Compare with all other unmatched cards
            for card2 in unmatched[1:]:
                if card1 in card_data and card2 in card_data:
                    similarity = calculate_visual_similarity(
                        card_data[card1][0], card_data[card2][0]
                    )
                    print(f"    Cards {card1+1} vs {card2+1}: similarity = {similarity:.3f}")
                    
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_match = card2
            
            # If good match found, pair them
            if best_match and best_similarity > 0.85:
                found_pairs.append((card1, best_match))
                unmatched.remove(card1)
                unmatched.remove(best_match)
                print(f"  ✅ Visual match: Cards {card1+1} & {best_match+1} (similarity: {best_similarity:.3f})")
            else:
                unmatched.remove(card1)
                print(f"  ❌ No good match for card {card1+1}")
    
    print(f"\n📊 SCANNING COMPLETE!")
    print(f"Pairs found: {len(found_pairs)}")
    print(f"Expected pairs: {TOTAL_CARDS // 2}")
    
    if len(found_pairs) == TOTAL_CARDS // 2:
        print("🎉 SUCCESS: All pairs identified!")
        
        # Convert to expected format
        result = {}
        for i, (card1, card2) in enumerate(found_pairs):
            result[f"pair_{i}"] = [card1, card2]
        
        return result
    else:
        print("❌ FAILED: Not all pairs found")
        return None

def calculate_visual_similarity(img1, img2):
    """
    Calculate visual similarity between two images
    """
    # Convert to same size grayscale
    gray1 = img1.convert('L').resize((64, 64), Image.Resampling.LANCZOS)
    gray2 = img2.convert('L').resize((64, 64), Image.Resampling.LANCZOS)
    
    # Convert to numpy arrays
    arr1 = np.array(gray1)
    arr2 = np.array(gray2)
    
    # Calculate normalized cross-correlation
    correlation = cv2.matchTemplate(arr1, arr2, cv2.TM_CCOEFF_NORMED)[0][0]
    
    return correlation

def calibrate_grid():
    """
    Calibrate grid positions
    """
    print("=== PAIR-SCANNING MEMORY GRID SOLVER v5.1 ===")
    print("This version scans in pairs and lets the game show matches!")
    
    input("\n[STEP 1] Position mouse over CENTER of TOP-LEFT card and press Enter...")
    topLeft = pyautogui.position()
    print(f"Top-Left: {topLeft}")
    
    input("\n[STEP 2] Position mouse over CENTER of BOTTOM-RIGHT card and press Enter...")
    bottomRight = pyautogui.position()
    print(f"Bottom-Right: {bottomRight}")
    
    return topLeft, bottomRight

def calculate_card_positions(topLeft, bottomRight):
    """
    Calculate card center positions
    """
    global card_centers
    card_centers.clear()
    
    grid_width = bottomRight.x - topLeft.x
    grid_height = bottomRight.y - topLeft.y
    
    card_width_step = grid_width / (GRID_COLS - 1)
    card_height_step = grid_height / (GRID_ROWS - 1)

    for i in range(TOTAL_CARDS):
        row = i // GRID_COLS
        col = i % GRID_COLS
        x = topLeft.x + (col * card_width_step)
        y = topLeft.y + (row * card_height_step)
        card_centers.append((int(x), int(y)))
    
    print(f"Grid mapped: {GRID_ROWS}x{GRID_COLS} = {len(card_centers)} positions")

def execute_known_solution(pair_data):
    """
    Execute solution by clicking known matching pairs
    """
    print("\n=== PHASE 2: EXECUTING KNOWN SOLUTION ===")
    
    pairs = list(pair_data.items())
    total_pairs = len(pairs)
    
    print(f"🎯 Ready to solve {total_pairs} pairs that we already identified!")
    input("Press Enter to execute the solution...")
    
    for i, (pair_name, card_indices) in enumerate(pairs):
        card1, card2 = card_indices
        
        print(f"\n🎮 Executing pair {i+1}/{total_pairs}: Cards {card1+1} & {card2+1}")
        
        # Click first card
        print(f"  Clicking card {card1+1}...")
        pyautogui.click(card_centers[card1], duration=CLICK_PAUSE)
        time.sleep(0.8)
        
        # Click second card
        print(f"  Clicking card {card2+1}...")
        pyautogui.click(card_centers[card2], duration=CLICK_PAUSE)
        time.sleep(1.5)  # Wait for match animation
        
        print(f"  ✅ Pair {i+1} executed!")
    
    print(f"\n🏆 ALL {total_pairs} PAIRS EXECUTED!")

def main():
    try:
        print("Pair-Scanning Memory Grid Solver v5.1")
        print("=" * 60)
        print("Smart approach: Scan in pairs, let game show matches!")
        
        # Setup
        top_left, bottom_right = calibrate_grid()
        calculate_card_positions(top_left, bottom_right)
        
        print(f"\n⚙️  Settings:")
        print(f"   Card flip delay: {CARD_FLIP_DELAY}s")
        print(f"   Pair delay: {PAIR_DELAY}s") 
        print(f"   Match wait: {MATCH_WAIT}s")
        
        input(f"\n🚀 Ready to scan {TOTAL_CARDS} cards in pairs. Press Enter to start...")
        
        start_time = time.time()
        
        # Phase 1: Smart pair scanning
        pair_data = scan_card_pairs()
        
        if pair_data is None:
            print("\n❌ SCANNING FAILED")
            print("💡 Tips:")
            print("   - Check 'debug_cards' folder to see captured images")
            print("   - Adjust CARD_FLIP_DELAY if cards flip slowly")
            print("   - Adjust MATCH_WAIT if game needs more time to show matches")
            return
        
        print(f"\n✅ SUCCESS: All {len(pair_data)} pairs identified!")
        
        # Phase 2: Execute the known solution
        execute_known_solution(pair_data)
        
        end_time = time.time()
        duration = end_time - start_time
        
        print("\n" + "=" * 60)
        print("🏆 PUZZLE COMPLETED SUCCESSFULLY!")
        print(f"⏱️  Total time: {duration:.2f} seconds")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n⏹️  Operation cancelled by user.")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        print("\n💡 Make sure game window is visible and active")

if __name__ == "__main__":
    main()