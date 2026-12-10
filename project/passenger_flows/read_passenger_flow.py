import numpy as np

# load the passenger flow data
flow = np.load(r"C:\Users\khale\Desktop\ECE1508 Project\MetaGym\metagym\liftsim\environment\mansion\person_generators\mansion_flow.npy")

# inspect basic properties
print("Data type:", type(flow))
print("Shape:", flow.shape)
print("Dimensions:", flow.ndim)
print("Data type:", flow.dtype)

# display contents
print(flow)

np.savetxt(r"C:\Users\khale\Desktop\ECE1508 Project\MetaGym\metagym\liftsim\environment\mansion\person_generators\mansion_flow.csv", flow, delimiter=",")