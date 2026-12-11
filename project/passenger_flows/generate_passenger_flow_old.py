
import numpy as np

directory = r"C:\Users\khale\Desktop\ECE1508 Project\MetaGym\project\config"

# load original traffic file
flow = np.load(directory+r"\mansion_flow.npy")

# extract building information
numFloors = int(flow[0, 0])
numIntervals = flow.shape[0]

# validate original dimensions
expectedColumns = 2 + numFloors * (numFloors + 1)

if flow.shape[1] != expectedColumns:
    raise ValueError("Unexpected mansion_flow.npy dimensions")

# reshape passenger data
# dimensions: time intervals x origin floors x (arrival count + destination probabilities)
passengerData = flow[:, 2:].reshape(numIntervals, numFloors, numFloors + 1)

# extract total expected passenger arrivals per interval
totalArrivalsPerInterval = 10.0


# --------------------------------------------------
# UPPEAK TRAFFIC
# --------------------------------------------------

uppeakFlow = flow.copy()
uppeakData = passengerData.copy()

# reset arrival counts and destination probabilities
uppeakData[:, :, :] = 0.0

# all passengers originate from floor 1
uppeakData[:, 0, 0] = totalArrivalsPerInterval

# distribute destinations equally across floors 2 to 10
uppeakData[:, 0, 2:] = 1.0 / (numFloors - 1)

# assign uniform destination probabilities to inactive origins
# (each floor can travel to every other floor)
for floor in range(numFloors):
    for destination in range(numFloors):
        if floor != destination:
            uppeakData[:, floor, destination + 1] = (1.0 / (numFloors - 1))

# replace passenger data in original structure
uppeakFlow[:, 2:] = uppeakData.reshape(numIntervals, -1)

# save uppeak file
np.save(directory+r"\uppeak_flow.npy", uppeakFlow)


# --------------------------------------------------
# DOWNPEAK TRAFFIC
# --------------------------------------------------

downpeakFlow = flow.copy()
downpeakData = passengerData.copy()

# reset arrival counts and destination probabilities
downpeakData[:, :, :] = 0.0

# distribute arrivals equally across floors 2 to 10
arrivalsPerFloor = totalArrivalsPerInterval / (numFloors - 1)

downpeakData[:, 1:, 0] = arrivalsPerFloor

# all passengers travel to floor 1
downpeakData[:, 1:, 1] = 1.0

# assign valid destination probabilities to inactive floor 1
for destination in range(1, numFloors):
    downpeakData[:, 0, destination + 1] = (1.0 / (numFloors - 1))

# replace passenger data in original structure
downpeakFlow[:, 2:] = downpeakData.reshape(numIntervals, -1)

# save downpeak file
np.save(directory+r"\downpeak_flow.npy", downpeakFlow)


# --------------------------------------------------
# VALIDATE OUTPUT
# --------------------------------------------------

print("Uppeak shape:", uppeakFlow.shape)
print("Downpeak shape:", downpeakFlow.shape)

print("\nExpected arrivals per interval:")
print("Uppeak:", uppeakData[:, :, 0])
print("Downpeak:", downpeakData[:, :, 0])

print("\nDestination probability sums:")
print("Uppeak:", uppeakData[0, :, 1:].sum(axis=1))
print("Downpeak:", downpeakData[0, :, 1:].sum(axis=1))

print("\nFiles generated successfully!")
