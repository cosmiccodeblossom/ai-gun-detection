# AI Gun Detection System
### A Deep Learning and Computer Vision Project

## About the Project

This project started from my interest in exploring how Artificial Intelligence could make conventional CCTV monitoring more proactive.

I developed a computer vision prototype to detect guns in visual data using deep learning. I worked on collecting and preparing image and video data, training an object detection model, and eventually making the system work with a real-time camera feed.

Through this project, I wanted to understand how object detection models work in practical situations and how they can be integrated into real-world applications.

## Objectives

- Explore object detection using deep learning.
- Understand how computer vision models process images and videos.
- Train a model using a collected and prepared dataset.
- Implement real-time detection using a webcam.
- Integrate detection results with an automated alert system.

## Technologies Used

- Python
- OpenCV
- YOLO (Ultralytics)
- NumPy
- TensorFlow / PyTorch 
- Google Colab
- Roboflow

## How It Works

1. **Data Collection:** Collected and organized images and videos for model development.
2. **Data Preparation:** Prepared the dataset for object detection.
3. **Model Training:** Trained an object detection model using Google Colab.
4. **Real-Time Detection:** Connected the trained model to a webcam feed.
5. **Detection Processing:** Used confidence thresholds and consecutive-frame confirmation to reduce isolated detections.
6. **Alert System:** Integrated Telegram notifications to send alerts when a detection was confirmed.

## Key Features

- Real-time camera-based object detection.
- Image resizing and contrast enhancement.
- YOLO-based object detection.
- Object tracking.
- Frame-based detection confirmation.
- Telegram alert notifications.
- Local alert logging.

## Challenges and Learnings

While developing this project, I explored several practical challenges:

- Understanding how object detection models work.
- Preparing datasets for model training.
- Handling variations in lighting and image quality.
- Choosing suitable confidence thresholds.
- Reducing false detections.
- Maintaining consistent detections across video frames.
- Integrating a trained model with a real-time application.

This project helped me gain practical exposure to computer vision, deep learning and the process of developing an AI-based application.

## Future Improvements

I would like to explore:

- Improving detection accuracy under different environmental conditions.
- Evaluating model performance using appropriate metrics.
- Reducing false positives and false negatives.
- Exploring more effective approaches to temporal consistency.
- Investigating how representation learning can improve visual recognition systems.

## Dataset

The project involved collecting, organizing and preprocessing image and video data for object detection model development.

Roboflow was used as part of the dataset preparation workflow.

Dataset sources, versions and licensing information can be documented as the project develops.

## Results and Performance

During testing, the system achieved approximately 90–92% accuracy (based on the evaluation method used during development).

The alert system also records important detection details:

**Timestamp:** Date and time of the detection.

**Location:** Configured location associated with the monitoring device.

**Device Information:** Name of the device running the system.

**Alert ID**: Unique identifier generated for each alert.

**Detection Confidence:** Confidence score associated with the detected object.

This information is included in the Telegram notification and local alert logs to help review detection events.

## Current Status

An experimental computer vision prototype with real-time camera detection and Telegram alert integration.

Further testing and evaluation are needed to assess its reliability across different environments.

**Note:** This project is an experimental prototype and is not intended to replace professional security systems or human verification.

## About Me

I am an undergraduate Computer Science and Engineering student specializing in Artificial Intelligence and Machine Learning.

I am interested in Computer Vision, Machine Learning and understanding how intelligent systems learn and represent information. I enjoy exploring AI concepts through independent projects and practical experimentation.
