"""Mutually exclusive paired outcome for one ground-truth object."""
def group(detected_640,detected_1280):
 return 'A' if detected_640 and detected_1280 else 'B' if detected_640 else 'C' if detected_1280 else 'D'
