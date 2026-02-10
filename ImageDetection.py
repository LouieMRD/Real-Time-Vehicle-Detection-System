#Image detection

import cv2 as cv
import numpy as np

# load MobileNet pretrained model
try:
    net = cv.dnn.readNetFromCaffe(
        "deploy.prototxt",
        "mobilenet_iter_73000.caffemodel"
    )
    print("model has been loaded successfully")
except Exception as error:
    print("failed to load model: " + str(error))
    
    
# classes model can detect 
CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow",
           "diningtable", "dog", "horse", "motorbike", "person",
           "pottedplant", "sheep", "sofa", "train", "tvmonitor"]

# loading image
#img = cv.imread("TestData/yellow-beetle.jpg")
#img = cv.imread("TestData/yellow-mini.jpeg")
#img = cv.imread("TestData/yellow-lambourgini.jpeg")
img = cv.imread("TestData/yellow-mini-cooper-s-mkiii-1971-C26HR3.jpg")



# When everything done, release the capture


img = cv.GaussianBlur(img, (1, 1), 0)
(h, w) = img.shape[:2]

max_dim = 600
scale = max_dim / max(h, w)
new_w = int(w * scale)
new_h = int(h * scale)
cropped_img = cv.resize(img, (new_w, new_h))


# image processing
blob = cv.dnn.blobFromImage(cropped_img, 0.007843, (300,300), 127.5)


def detect_yellow(img, bbox):
    x1, y1, x2, y2 = bbox

    hsv = cv.cvtColor(img, cv.COLOR_BGR2HSV)
    
    #crop to size of boundig box
    ROI = hsv[y1:y2, x1:x2]
    
    ##define colour range
    lower_yellow = np.array([15, 80, 80])
    upper_yellow = np.array([34, 255, 255])
    
    ##define mask
    mask = cv.inRange(ROI, lower_yellow, upper_yellow)
   
    #find ratio of yellow pixels
    yellow_ratio = np.sum(mask > 0) / mask.size
    
    print(yellow_ratio)
    
    if yellow_ratio > 0.25:
        return True
    else:
        return False
    
    
        
#run detection
net.setInput(blob)
results = net.forward()

for i in range(results.shape[2]):
    confidence = round(results[0, 0, i, 2], 2)
    
    id = int(results[0, 0, i, 1])
    if confidence > 0.5:
        x1,y1, x2, y2 = results[0, 0, i, 3:7]
        (h, w) = img.shape[:2]
        
        #scale bounding box
        x1, x2 = int(x1 * w), int(x2 * w)
        y1, y2 = int(y1 * h), int(y2 * h)
        
        #
        bbox = (x1, y1, x2, y2)
    
        if detect_yellow(img, bbox) and CLASSES[id] == "car":
            cv.rectangle(img, (x1, y1), (x2, y2), (0, 100, 0), 2)
            cv.putText(img, f'{CLASSES[id]}:{confidence*100:.2f}',
                (x1, y1-10), cv.FONT_HERSHEY_SIMPLEX, 1, 
                (255, 100, 50), 2)
  


# Show result
cv.imshow("Car", img)
cv.waitKey(0)
cv.destroyAllWindows()