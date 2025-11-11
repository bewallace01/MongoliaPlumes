# Detecting Coal Power Plant Emissions in Ulaanbaatar Using Satellite Imagery and Machine Learning

#### *Project by Bailey Wallace*

### Summary:
The primary goal of this project is to develop and validate a machine learning algorithm capable of accurately classifying (identifying plume presence) and segmenting (locating plume boundaries pixel-by-pixel) coal-burning power plant plumes in Ulaanbaatar, Mongolia using high-resolution satellite imagery. This method aims to serve as an effective monitoring tool, especially where ground measurements are unavailable.

### Problem statement: 
Ulaabaatar experiences severe wintertime air pollution primarily due to coal combustion for heating and power generation. Traditional ground-based monitoring networks are sparse and limited in spatial coverage.

### Objectives/Questions:
- Can high-resolution satellite imagery detect and map coal-burning plumes?
- How accurately can a machine learning model classify and segment these plumes?
- Can this approach support future air quality monitoring frameworks in data-scarce environments?

### Data:
- **Source:** Planet Laboratories Planet-Scope satellites.
- **Imagery Type:** Three-band (RGB) satellite images.
- **Ground Resolution:** 3 m/pixel.
- **Time Span:** approximately 4 months (e.g., November 2024 to February 2025) 

### Python packages: 
matplotlib.pyplot, glob, rasterio, numpy, pandas, PyTorch, TensorFlow.keras, sklearn, os, itertools, PIL

### Planned methods/approach:
1. **Data Preprocessing**
    - Import and standardize PlanetScope RGB imagery
    - Normalize pixel values and resize to model-compatible dimensions
    - Create binary masks for plume vs. non-plume regions
2. **Model Development**
    - **Classification model:** CNN for image-level plume detection
    - **Segmentation model:** U-Net or similar architecture for pixel-wise plume mapping
3. **Validation & Evaluation**
    - Use labeled data to assess model accuracy, precision, recall, and IoU
    - Compare segmentation results with visual inspection

### Expected outcomes:
- A trained ML model capable of detecting and delineating plume features in RGB imagery
- Quantitative performance metrics for model validation
- Visualized results showing plume extents over time and space

### Reference:
Scott, S. R., Hailemariam, P. E., Bhave, P. V., Bergin, M. H., & Carlson, D. E. (2023). Identifying Waste Burning Plumes Using High-Resolution Satellite Imagery and Machine Learning: A Case Study in the Maldives. Environmental Science & Technology Letters, 10(8), 642–648. <https://doi.org/10.1021/acs.estlett.3c00225>
