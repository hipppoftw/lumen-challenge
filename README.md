# Lumen Challenge

## Overview
This project analyzes a city-walk video and generates real-time narrative captions using AI. It consists of two main components:

1. **Object Detection (`obj_det.py`)**: Processes video frames with YOLO, detects objects, and pushes detection events to a Redis pub/sub queue.
2. **Narrator (`narator.py`)**: Listens to the Redis queue, uses GPT-based AI to transform object events into natural-language narrations.

Both services run independently and communicate through a Redis message broker.

---

## Prerequisites
- [Python 3.8+](https://www.python.org/) (You may want to use a virtual environment)
- [Docker](https://docs.docker.com/get-docker/) + [Docker Compose](https://docs.docker.com/compose/)
- An [OpenAI API key](https://platform.openai.com/account/api-keys)
- Download the YOLOv8 model (e.g., `yolo11n.pt`).
- Ensure your video file named `challenge_color_848x480.mp4` is present in the project directory.

---

## Quick Start

### 1. Start Redis using Docker Compose
```bash
docker-compose up -d
```

### 2. Install Python requirements
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Set up your `.env` file
Create a `.env` file in the project root containing:
```
OPENAI_API_KEY=sk-...
```
Replace with your actual OpenAI API key.

### 4. Run the Object Detection service (`obj_det.py`)
This script sends detection batches (from the video) to Redis.
```bash
python obj_det.py
```

### 5. Run the Narrator service (`narator.py`)
This script listens to Redis, produces narration, and prints output.
```bash
python narator.py
```

*You can run each Python script in a separate terminal window/tab.*

---

## Project Structure
- `obj_det.py`           → YOLO video analysis, event batching, publishes to Redis (main functionality)
- `narator.py`           → Listens for events, generates narrations via OpenAI LLM (main functionality)
- `video_test_detection.py` → **(Testing Only)** Visualizes YOLO model detections on video frames, used just to test and see how the YOLO network performs (not part of core pipeline)
- `docker-compose.yml`   → Starts Redis as container
- `redis_bus_event.py`   → Simple Redis connection helper
- `.env`                 → Environment variables (keep your API keys secret!)

---

## Notes
- If you change video/model file names, update the paths in `obj_det.py`.
- For a different OpenAI model, adjust the `model` parameter in `narator.py`.
- Both services must run at the same time, and Redis must be running.
- Output narration will print to the terminal running `narator.py`.

---

## Troubleshooting
- **Redis not reachable?** Make sure Docker is running and `docker-compose up -d` succeeded.
- **Missing packages?** Activate your venv and reinstall: `pip install -r requirements.txt`.
- **No narration output?** Check your OpenAI API key and ensure `narator.py` is running.
- **YOLOv8 errors?** Confirm the model `.pt` file and required video are present in the directory.

---

## Example Usage
When running both scripts, after several seconds you'll see output like:
```
A person is walking a dog across the street.
SKIP
A car stops near a traffic light.
```

---

*Happy hacking!* 
