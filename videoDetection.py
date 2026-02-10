import cv2 as cv
import numpy as np

# Load MobileNet SSD model
try:
    net = cv.dnn.readNetFromCaffe(
        "deploy.prototxt",
        "mobilenet_iter_73000.caffemodel"
    )
    print("Model loaded successfully.")
except Exception as error:
    print("Failed to load model:", error)
    exit()

# class labels model can detect
CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", 
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", 
    "motorbike", "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# used to detect yellow cars later in program
def detect_yellow(frame, bbox):
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w - 1, x2)
    y2 = min(h - 1, y2)
    ROI = frame[y1:y2, x1:x2]
    
    hsv = cv.cvtColor(ROI, cv.COLOR_BGR2HSV)
    
    # wide yellow threshold
    lower_yellow1 = np.array([15, 80, 80])
    upper_yellow1 = np.array([35, 255, 255])
    
    lower_yellow2 = np.array([10, 80, 50])
    upper_yellow2 = np.array([40, 255, 255])
    
    #masks
    mask1 = cv.inRange(hsv, lower_yellow1, upper_yellow1)
    mask2 = cv.inRange(hsv, lower_yellow2, upper_yellow2)
    mask = mask1 | mask2
    
    yellow_ratio = np.sum(mask > 0) / mask.size
    if yellow_ratio > 0.25:
        return True
    else:
        return False
    
# used to detect yellow cars later in program
def detect_green(frame, bbox):
    x1, y1, x2, y2 = bbox
    h, w = frame.shape[:2]
    
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w - 1, x2)
    y2 = min(h - 1, y2)
    ROI = frame[y1:y2, x1:x2]
    
    hsv = cv.cvtColor(ROI, cv.COLOR_BGR2HSV)
    
    # wide yellow threshold
    lower_green1 = np.array([35, 80, 80])
    upper_green1 = np.array([85, 255, 255])
    
    lower_green2 = np.array([40, 50, 50])
    upper_green2 = np.array([90, 255, 255])

    
    #masks
    mask1 = cv.inRange(hsv, lower_green1, upper_green1)
    mask2 = cv.inRange(hsv, lower_green2, upper_green2)
    mask = mask1 | mask2
    
    green_ratio = np.sum(mask > 0) / mask.size
    if green_ratio > 0.25:
        return True
    else:
        return False

#cap = cv.VideoCapture("TestData/The Big Yellow Car Show ´¢£ July 2025 ´¢£ Knutsford [3tF2kU9QNNk] trimmed.mp4")
#cap = cv.VideoCapture("greenBus2.mp4")
cap = cv.VideoCapture("TestData/Driving Downtown - New York City 4K - USA [7HaJArMDKgI].mp4")

# tracker
tracking = False
trackerType = 'MOSSE'
track_cars = cv.legacy.MultiTracker_create()

# global variables used to count things
yellow_car_num = 0
frame_num = 0
detect_frame_num = 20
process_width, process_height = (640, 360)

prev_car = []


#intersection over untion 
def IoU(box1, box2): #based of code https://www.v7labs.com/blog/intersection-over-union-guide
    
    #intersection of where both boxes ovrlap 
    intersection_width = min(box1[2], box2[2]) - max(box1[0], box2[0])
    intersection_height = min(box1[3], box2[3]) - max(box1[1], box2[1])
    
    if intersection_width <= 0 or intersection_height <= 0:
        return 0
    
    #get area
    intersection_area = intersection_width * intersection_height

    # get each boxes area
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = box1_area + box2_area - intersection_area

    # Calculate IoU
    iou = intersection_area / union_area if union_area > 0 else 0
    return iou

#
def car_unique_check(new_box, old_box):
    for box in prev_car: #compare seen car bpxes to new boxes
        if IoU(new_box, box) > 0.3: #if 30% similar to old box not new
            return False
    return True

#video loop
while True:
    ret, frame = cap.read()  # if frame is read OK ret is True
    frame_num += 1
    if not ret:
        print("no next frame or video can't be read")
        break

    # edit frame for easier detection here
    # making frame smaller for tracker - works well with smaller frame
    frame_small = cv.resize(frame, (process_width, process_height))

    if frame_num % detect_frame_num == 0:
        # detect every N frames
        track_cars = cv.legacy.MultiTracker_create()  # reset trackers
        tracking = False  # no tracking until mobileNet detects

        # object detection
        blob = cv.dnn.blobFromImage(frame_small, 0.007843, (300, 300), 127.5)
        net.setInput(blob)
        results = net.forward()

        # this loop gets results from detection and if they are car then detect
        # if they are yellow. If yellow draw bounding box
        if results.shape[2] > 0:
            for i in range(results.shape[2]):
                
                confidence = round(results[0, 0, i, 2], 2)
                id = int(results[0, 0, i, 1])
                
                if confidence > 0.35 and CLASSES[id] in ["car", "bus", "motorbike"]:
                    # multiply image coordinates by pixel size
                    x1, y1, x2, y2 = results[0, 0, i, 3:7]
                    ih, iw, ic = frame.shape
                    x1, x2 = int(x1 * iw), int(x2 * iw)
                    y1, y2 = int(y1 * ih), int(y2 * ih)
                    
                    bbox_xyxy = (x1, y1, x2, y2)  #for yellow detection
                    bbox_tracker = (x1, y1, x2 - x1, y2 - y1)  #  for trackers
                    
                    if detect_yellow(frame_small, bbox_xyxy) or detect_green(frame_small, bbox_xyxy):
                        # draw box around detected yellow cars
                        cv.rectangle(frame, (x1, y1), (x2, y2), (0, 100, 0), 2)
                        cv.putText(frame, f'{CLASSES[id]}:{confidence*100:.2f}', 
                                   (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 100, 50), 2)
                          
                        
                        if car_unique_check(bbox_xyxy, prev_car):
                            yellow_car_num += 1
                            print("punches 🤜😢:", yellow_car_num)
                            prev_car.append(bbox_xyxy)

                  
                        #add to trackers
                        tracker = cv.legacy.TrackerMedianFlow_create()  # create tracker
                        track_cars.add(tracker, frame_small, bbox_tracker)
                        tracking = True
    else:
        if tracking:
            # run if a detecting success
            success, boxes, = track_cars.update(frame_small)
            if success:
                for (x, y, w, h) in boxes:  # draw bbox  around detections
                    x, y, w, h = int(x), int(y), int(w), int(h)
                    cv.rectangle(frame, (x, y), (x + w, y + h), (0, 100, 0), 2)

    # Display the resulting frame
    tmp = cv.resize(frame, (0, 0), fx=1, fy=1)
    cv.imshow('video', tmp)

    if cv.waitKey(1) == ord('q'):
        break

cap.release()
cv.destroyAllWindows()




