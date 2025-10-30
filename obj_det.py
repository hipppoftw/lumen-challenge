import cv2 
import datetime 
from ultralytics import YOLO 
import sys 
import json 
from redis_bus_event import r 


channel = 'messages' #The channel to publish the messages to

model = YOLO("models/yolo11n.pt")
video_path = "challenge_color_848x480.mp4"

WINDOW_SEC = 3          # Sets the time window (in seconds) for batching detections.
PUBLISH_EMPTY = False   # If true, publishes even empty batches; here batches are skipped if empty.

# Get FPS for timestamps
cap = cv2.VideoCapture(video_path)         
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0    
cap.release()                              

current_win_id = None 
batch_items=[] 

def pubish_batch(items): #Publishes the batch items to the channel
    msg = json.dumps(items, ensure_ascii = False) #Converts the items to a JSON string
    print(msg, flush = True)
    r.publish(channel = "messages", message = msg) #Publishes the JSON batchto the channel


# Stream results frame-by-frame with tracker enabled
results = model.track(
    source=video_path,       
    tracker="bytetrack.yaml", # Use ByteTrack algorithm for object tracking.
    stream=True,              
    verbose=False,            
    show=False                
)

for frame_idx, result in enumerate(results):
    # Timestamp from frame index & FPS
    ts = str(datetime.timedelta(seconds=frame_idx / fps)).split('.')[0]
    t_sec = frame_idx / fps # Exact time in seconds.
    class_names = result.names
    win_id = int(t_sec // WINDOW_SEC) # Which batch window this frame belongs to.
    
    if current_win_id is None: # First batch? Set batch window.
        current_win_id = win_id
    elif win_id != current_win_id: # New batch window? Publish previous batch.
        if batch_items or PUBLISH_EMPTY:
            pubish_batch(batch_items)
        batch_items = [] # Start new batch.
        current_win_id = win_id
        
            
    boxes = result.boxes 
    if boxes is None: 
        continue
    
    for box in boxes:
        conf = float(box.conf[0]) #Probability of detection.
        if conf < 0.4: #If probability is less than 0.4, skip this box.
            continue

        cls = int(box.cls[0])
        class_name = class_names[cls] 
        track_id = int(box.id[0]) if box.id is not None else -1  


        data = {
            "ts" : ts, # Timestamp string (H:M:S).
            "t_sec": round(t_sec,3), # Timestamp in seconds (float).
            "frame_idx": frame_idx, # Frame index.
            "cls": class_name, # Object type (as string).
            "track_id": track_id, # Object's tracking ID in this session.
            "conf": round(conf, 3) # Probability score (float).

        }
        batch_items.append(data) # Add to current batch.
        
if current_win_id is not None and (batch_items or PUBLISH_EMPTY): # After processing all frames, publish any remaining batch:
    pubish_batch(batch_items)    
        



