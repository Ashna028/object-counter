# CountVision — Object Counter

Count objects from one photo instead of counting by hand. Spread coins, seeds, pills or stock items on a plain background. Take a photo. CountVision separates the items, numbers each one on the photo and gives you the total with a size breakdown.

## What it does

- Counts objects in an uploaded photo with OpenCV
- Numbers every object on the result photo so the count is easy to verify
- Splits items that touch each other with a distance transform plus watershed step
- Lets you tune the minimum object size to ignore dust or surface print
- Detects dark objects, light objects or chooses the mode automatically
- Reports average size, largest size, smallest size and frame coverage
- Classifies each object as Small, Medium or Large against the median size
- Saves every count to a small history with your own label
- Downloads the numbered result photo or a CSV file with one row per object
- Includes a sample tray photo so anyone can try it in one click

## Interface

- Light warm theme with a dark mode toggle
- Hero panel showing how numbered markers look on a tray
- Live stat cards for counts done, items counted plus average per count
- Animated total with a frame-coverage ring
- Size breakdown bars for Small, Medium plus Large objects
- Recent counts with total badges
- Matching numbered-dots favicon

## How it works

1. The photo is resized if needed, converted to grayscale and blurred to calm noise
2. Otsu thresholding separates the objects from the background
3. Morphological cleanup removes specks and closes small holes
4. A distance transform finds one peak inside each object, even when items touch
5. Watershed splitting draws a border between touching items
6. Contours above the minimum size are measured, sorted in reading order and numbered

## Tech used

- Python
- Flask
- OpenCV (thresholding, morphology, distance transform, watershed, contours)
- NumPy
- SQLite for the count history
- HTML, CSS and JavaScript for the front end

## Run it locally

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## How to use it

1. Click **Try the sample tray photo** for an instant demo, or drop in your own photo
2. Add a label such as "Coins in the till" if you want the count saved with a name
3. Press **Count objects** and check the numbered markers against the real items
4. Adjust the minimum size or the split setting if anything was missed or merged
5. Download the result photo or the CSV file for your records

## Tips for a reliable count

- Use a plain background with a strong colour contrast against the items
- Spread the items out so they overlap as little as possible
- Shoot from directly above in even light
- Avoid shadows across the tray, since a hard shadow can look like an object

## Project structure

```
app.py                  Flask app with the count, demo and export routes
counter_engine.py       Thresholding, watershed splitting, measuring, annotation
templates/index.html    The full single-page interface
static/favicon.svg      Numbered-dots favicon
tests/test_counter.py   Local checks with synthetic photos of known counts
requirements.txt        Python dependencies
data/                   SQLite count history (created on first run)
```
