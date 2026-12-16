###
### PURPOSE: Read passenger-flow data from .npy files and save as .csv files for easier viewing.
###

import numpy as np
 
traffic_patterns = ["mansion", "interfloor", "uppeak", "downpeak", "mixed"]

# iterate through the different traffic patterns and process each one
for traffic in traffic_patterns:
    print(f"Processing traffic type: {traffic}")

    # load the passenger flow data from project environment folder
    flow = np.load(r"C:\Users\khale\Desktop\ECE1508 Project\MetaGym\metagym\liftsim\environment\mansion\person_generators\\" + traffic + "_flow.npy")

    # print basic properties
    # print("Data type:", type(flow))
    # print("Shape:", flow.shape)
    # print("Dimensions:", flow.ndim)
    # print("Data type:", flow.dtype)

    # save as a CSV file to make the contents viewable 
    np.savetxt(r"C:\Users\khale\Desktop\ECE1508 Project\MetaGym\project\passenger_flows\.csv Files\\" + traffic + "_flow.csv", flow, delimiter=",")