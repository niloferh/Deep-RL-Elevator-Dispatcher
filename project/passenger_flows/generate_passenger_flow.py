###
### PURPOSE: Generate passenger-flow data for uppeak, downpeak, interfloor, and mixed traffic patterns.
###

import os
import numpy as np

# SETUP
# location to store flows
directory = r"C:\Users\khale\Desktop\ECE1508 Project\MetaGym\project\passenger_flows\.npy Files"

# input file path for the original passenger flow data - mansion_flow.npy
inputFile = os.path.join(directory, "mansion_flow.npy")

# define constants for passenger flow generation
numFloors = 10
mixedIntervals = 288      # 288, 5-minute intervals in 24-hours
intervalDuration = 300  # seconds = 5 mins

# expected arrivals per 5-minute interval - from literature (Barney's Elevator Traffic Handbook)
uppeakArrivals = np.array([29, 38, 50, 63, 76, 91, 105, 120, 81, 52, 35, 28], dtype=float)

downpeakArrivals = np.array([22, 47, 180, 115, 71, 46, 33, 26, 24, 24, 23, 25], dtype=float)

interfloorUpArrivals = np.array([10, 6, 10, 10, 11, 14, 13, 10, 17, 14, 12, 16], dtype=float)

interfloorDownArrivals = np.array([6, 8, 6, 6, 14, 10,13, 13, 15, 18, 20, 16], dtype=float)


# load original passenger flow file - mansion_flow.npy
originalFlow = np.load(inputFile)

expectedColumns = 2 + numFloors * (numFloors + 1)

assert originalFlow.shape == (mixedIntervals, expectedColumns), (f"Unexpected input shape: {originalFlow.shape}")

# reshape passenger data into: [interval, origin floor, arrival + destination probabilities]
passengerData = originalFlow[:, 2:].reshape(mixedIntervals, numFloors, numFloors + 1)


# DEFINE FUNCTIONS FOR PASSENGER FLOW GENERATION
def initialize_flow():
    '''
    Initialize passenger-flow data with zero arrivals and valid uniform destination probabilities for every origin floor.
    '''

    data = np.zeros_like(passengerData)

    for origin in range(numFloors):
        for destination in range(numFloors):

            if origin != destination:
                data[:, origin, destination + 1] = 1.0 / (numFloors - 1)

    return data


def assign_uppeak(data, interval, arrivals):
    '''
    Assign uppeak passenger demand.
    All passengers originate from floor 1 and travel to floors 2-10.
    Destinations are distributed uniformly across floors 2-10.
    '''

    data[interval, :, 0] = 0.0

    # all arrivals originate from floor 1
    data[interval, 0, 0] = arrivals

    # clear floor 1 destination probabilities
    data[interval, 0, 1:] = 0.0

    # distribute destinations uniformly across floors 2-10
    data[interval, 0, 2:] = 1.0 / (numFloors - 1)


def assign_downpeak(data, interval, arrivals):
    '''
    Assign downpeak passenger demand.
    Passengers originate from floors 2-10 and travel to floor 1.
    Arrivals are distributed uniformly across floors 2-10.
    '''

    data[interval, :, 0] = 0.0

    arrivalsPerFloor = arrivals / (numFloors - 1)

    for origin in range(1, numFloors):

        # distribute arrivals equally across upper floors
        data[interval, origin, 0] = arrivalsPerFloor

        # clear destination probabilities
        data[interval, origin, 1:] = 0.0

        # all passengers travel to floor 1
        data[interval, origin, 1] = 1.0


def assign_interfloor(data, interval, upArrivals, downArrivals):
    '''
    Assign interfloor passenger demand.

    Upward arrivals are distributed uniformly across floors 1-9.
    Downward arrivals are distributed uniformly across floors 2-10.

    Each origin floor can have both upward and downward demand.
    Destination probabilities are weighted according to the
    relative upward and downward arrival rates at that floor.
    '''

    data[interval, :, 0] = 0.0

    for origin in range(numFloors):

        # calculate upward and downward arrival rates for this floor
        upRate = 0.0
        downRate = 0.0

        if origin < numFloors - 1:
            upRate = upArrivals / (numFloors - 1)

        if origin > 0:
            downRate = downArrivals / (numFloors - 1)

        totalRate = upRate + downRate

        # assign total expected arrivals for this origin floor
        data[interval, origin, 0] = totalRate

        # clear destination probabilities
        data[interval, origin, 1:] = 0.0

        # no arrivals: retain a valid uniform destination distribution
        if totalRate == 0.0:

            for destination in range(numFloors):
                if destination != origin:
                    data[interval, origin, destination + 1] = (1.0 / (numFloors - 1))

            continue

        # calculate the proportion of upward and downward demand
        upShare = upRate / totalRate
        downShare = downRate / totalRate

        # distribute upward destinations uniformly
        if upRate > 0.0:

            numUpDestinations = numFloors - origin - 1

            for destination in range(origin + 1, numFloors):
                data[interval, origin, destination + 1] = (upShare / numUpDestinations)

        # distribute downward destinations uniformly
        if downRate > 0.0:

            numDownDestinations = origin

            for destination in range(origin):
                data[interval, origin, destination + 1] = (downShare / numDownDestinations)


def validate_flow(data, name):
    '''
    Validate passenger arrivals and destination probabilities.
    '''

    #assert data.shape == (numIntervals, numFloors, numFloors + 1)
    assert data.shape[1:] == (numFloors, numFloors + 1)

    # arrivals must be nonnegative
    assert np.all(data[:, :, 0] >= 0.0)

    # destination probabilities must be nonnegative
    assert np.all(data[:, :, 1:] >= 0.0)

    # destination probabilities must sum to one for every origin
    probabilitySums = data[:, :, 1:].sum(axis=2)

    assert np.allclose(probabilitySums, 1.0), (f"{name}: destination probabilities do not sum to 1")

    # no passenger can travel to their origin floor
    for origin in range(numFloors):

        sameFloorProbability = data[:, origin, origin + 1]

        assert np.allclose(sameFloorProbability, 0.0), (f"{name}: same-floor destination probability found "f"for origin floor {origin + 1}")

    print(f"{name.upper()}")
    print(f"Shape: {data.shape}")
    print(f"Total expected arrivals: {data[:, :, 0].sum():.1f}")
    print(f"Average arrivals per 5 minutes: "f"{data[:, :, 0].sum(axis=1).mean():.3f}")
    print(f"Minimum arrivals per 5 minutes: "f"{data[:, :, 0].sum(axis=1).min():.1f}")
    print(f"Maximum arrivals per 5 minutes: "f"{data[:, :, 0].sum(axis=1).max():.1f}")
    print("Destination probabilities: valid")
    print()


def validate_interfloor(data):
    '''
    Validate interfloor-specific destination restrictions.
    '''

    validate_flow(data, "interfloor")

    # floor 1 can only have upward destinations (floors 2-10)
    assert np.allclose(data[:, 0, 2:].sum(axis=1),1.0)

    # top floor can only have downward destinations (floors 1-9)
    assert np.allclose(data[:, -1, 1:numFloors].sum(axis=1),1.0)


def save_flow(data, filename):
    '''
    Save generated passenger data while preserving the original
    metadata columns.
    '''

    outputFlow = originalFlow[:data.shape[0]].copy()

    outputFlow[:, 2:] = data.reshape(data.shape[0], -1)

    outputPath = os.path.join(directory, filename)

    np.save(outputPath, outputFlow)

    print(f"Saved: {outputPath}")


# GENERATE UPPEAK PASSENGER FLOW
upPeakData = initialize_flow()

for interval in range(mixedIntervals):

    profileIndex = interval % 12

    assign_uppeak(upPeakData, interval, uppeakArrivals[profileIndex])

validate_flow(upPeakData, "uppeak")
save_flow(upPeakData, "uppeak_flow.npy")


# GENERATE DOWNPEAK PASSENGER FLOW
downPeakData = initialize_flow()

for interval in range(mixedIntervals):

    profileIndex = interval % 12

    assign_downpeak(downPeakData, interval, downpeakArrivals[profileIndex])

validate_flow(downPeakData, "downpeak")
save_flow(downPeakData, "downpeak_flow.npy")


# GENERATE INTERFLOOR PASSENGER FLOW
interfloorData = initialize_flow()

for interval in range(mixedIntervals):

    profileIndex = interval % 12

    assign_interfloor(interfloorData, interval, interfloorUpArrivals[profileIndex], interfloorDownArrivals[profileIndex])

validate_interfloor(interfloorData)
save_flow(interfloorData, "interfloor_flow.npy")


# GENERATE MIXED WORKDAY PASSENGER FLOW - 3 HOURS
mixedIntervals = 36  # 36, 5-minute intervals in 3 hours

mixedData = np.zeros((mixedIntervals, numFloors, numFloors + 1))

# initialize destination probabilities
for floor in range(numFloors):
    for destination in range(numFloors):
        if destination != floor:
            mixedData[:, floor, destination + 1] = 1 / (numFloors - 1)

for interval in range(mixedIntervals):

    # determine current hour and five-minute profile index
    hour = (interval * 5) // 60
    profileIndex = interval % 12

    # first hour: uppeak (08:00-09:00)
    if hour == 0:
        assign_uppeak(mixedData, interval, uppeakArrivals[profileIndex])

    # second hour: interfloor (09:00-10:00)
    elif hour == 1:
        assign_interfloor(mixedData, interval, interfloorUpArrivals[profileIndex], interfloorDownArrivals[profileIndex])

    # third hour: downpeak (10:00-11:00)
    elif hour == 2:
        assign_downpeak(mixedData, interval, downpeakArrivals[profileIndex])

validate_flow(mixedData, "mixed")
save_flow(mixedData, "mixed_flow.npy")

print("Passenger-flow generation complete.")


# # GENERATE MIXED WORKDAY PASSENGER FLOW - 10 HOURS (INSTEAD OF 24)
# mixedIntervals = 120  # 120, 5-minute intervals in 10 hours

# mixedData = np.zeros((mixedIntervals, numFloors, numFloors + 1))

# # initialize destination probabilities
# for floor in range(numFloors):
#     for destination in range(numFloors):
#         if destination != floor:
#             mixedData[:, floor, destination + 1] = 1 / (numFloors - 1)

# for interval in range(mixedIntervals):

#     # determine current hour and five-minute profile index
#     hour = (interval * 5) // 60
#     profileIndex = interval % 12

#     # morning uppeak: 08:00-10:00
#     if 0 <= hour < 2:

#         assign_uppeak(mixedData, interval, uppeakArrivals[profileIndex])

#     # daytime interfloor: 10:00-16:00
#     elif 2 <= hour < 8:

#         assign_interfloor(
#             mixedData,
#             interval,
#             interfloorUpArrivals[profileIndex],
#             interfloorDownArrivals[profileIndex]
#         )

#     # evening downpeak: 16:00-18:00
#     elif 8 <= hour < 10:

#         assign_downpeak(mixedData, interval, downpeakArrivals[profileIndex])

# validate_flow(mixedData, "mixed")
# save_flow(mixedData, "mixed_flow.npy")



# print("Passenger-flow generation complete.")